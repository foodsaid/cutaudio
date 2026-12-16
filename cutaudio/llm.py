"""本机大模型：问一句、拿回一个 JSON。两种接口都能用：

  llm.api: ollama   Ollama 的 /api/chat（默认）
  llm.api: openai   OpenAI 兼容接口 /v1/chat/completions：llama.cpp server、LM Studio、vLLM 等

模型说的话一律按约定的格式严格检查（字段、类型、取值范围），不合格就抛 LLMBadAnswer——调用的地方当作“拿不准”，
交给规则或人核对，不会拿一个胡乱的回答去剪文件。"""
import json
import os

from .common import http_open


class LLMBadAnswer(ValueError):
    """模型的回答不是约定的格式。"""


# 每种用途的回答格式：字段 -> (类型, 是否必须)。int 都要求 0~100000
SCHEMAS = {
    '片头插话': {'first': (int, True)},
    '片尾口播': {'first': (int, True)},
    '核对复核': {'cut_has_story': (bool, True), 'story_line': ((int, None), False),
                 'kept_has_chat': (bool, True), 'chat_line': ((int, None), False), 'reason': (str, False)},
    '片尾正文': {'last': (int, True)},
    '标题备注': {'drop': (list, True)},
}
MAX_INT = 100000


def _as_int(v, k):
    if isinstance(v, bool):
        raise LLMBadAnswer(f'{k} 应是数字，回答的是 {v!r}')
    if isinstance(v, int):
        n = v
    elif isinstance(v, float) and v.is_integer():
        n = int(v)
    elif isinstance(v, str) and v.strip().lstrip('-').isdigit():
        n = int(v.strip())
    else:
        raise LLMBadAnswer(f'{k} 应是数字，回答的是 {v!r}')
    if not 0 <= n <= MAX_INT:
        raise LLMBadAnswer(f'{k} 超出范围：{n}')
    return n


def validate(purpose, obj):
    """按用途检查回答，返回整理好的 dict（数字字符串转成数字、多余的字段去掉）。没有登记格式的用途只要求是 JSON 对象。"""
    if not isinstance(obj, dict):
        raise LLMBadAnswer(f'回答不是 JSON 对象：{str(obj)[:60]}')
    schema = SCHEMAS.get(purpose)
    if schema is None:
        return obj
    out = {}
    for k, (typ, need) in schema.items():
        if k not in obj or obj[k] is None:
            if need:
                raise LLMBadAnswer(f'缺少 {k}')
            if k in obj:
                out[k] = None
            continue
        v = obj[k]
        if typ == (int, None) and isinstance(v, list):
            v = v[0] if v else 'null'           # 指了好几句（[4, 5]）：取第一句
        if typ == (int, None) and isinstance(v, str) and not v.strip().lstrip('-').isdigit():
            out[k] = None                       # 可以没有的序号写成了 "null"、"无"、""：当作没有
        elif typ is int or typ == (int, None):
            out[k] = _as_int(v, k)
        elif typ is bool:
            if isinstance(v, str) and v.strip().lower() in ('true', 'false'):
                v = v.strip().lower() == 'true'
            if not isinstance(v, bool):
                raise LLMBadAnswer(f'{k} 应是 true/false，回答的是 {v!r}')
            out[k] = v
        elif typ is str:
            out[k] = str(v)[:200]
        elif typ is list:
            if not isinstance(v, list) or len(v) > 1000:
                raise LLMBadAnswer(f'{k} 应是列表')
            out[k] = [int(x) for x in v if not isinstance(x, bool) and str(x).strip().isdigit() and int(x) <= MAX_INT]
    return out


def _endpoint(cfg, path):
    url = cfg['llm']['url'].rstrip('/')
    if cfg['llm'].get('api', 'ollama') == 'openai':
        base = url if url.endswith('/v1') else url + '/v1'
        return base + path
    return url + path


def _headers(cfg):
    h = {'Content-Type': 'application/json'}
    env = cfg['llm'].get('api_key_env')          # 只写环境变量的名字，密钥本身不进配置文件
    if env and os.environ.get(env):
        h['Authorization'] = f'Bearer {os.environ[env]}'
    return h


def chat_json(cfg, prompt, purpose='其他', timeout=300):
    """问一句，返回检查过的 JSON 对象。连不上、回答不合格都抛异常。"""
    import urllib.request
    api = cfg['llm'].get('api', 'ollama')
    msgs = [dict(role='user', content=prompt)]
    if api == 'openai':
        body = dict(model=cfg['llm']['model'], messages=msgs, temperature=0, stream=False,
                    response_format={'type': 'json_object'})
        url = _endpoint(cfg, '/chat/completions')
    elif api == 'ollama':
        body = dict(model=cfg['llm']['model'], stream=False, think=False, format='json',
                    options=dict(temperature=0, num_ctx=16384), messages=msgs)
        url = _endpoint(cfg, '/api/chat')
    else:
        raise ValueError(f"llm.api 只能是 ollama 或 openai，配置里写的是 {api!r}")
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=_headers(cfg))
    resp = json.loads(http_open(req, timeout=timeout).read())
    try:
        text = resp['choices'][0]['message']['content'] if api == 'openai' else resp['message']['content']
    except (KeyError, IndexError, TypeError):
        raise LLMBadAnswer('接口返回的格式不对')
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        raise LLMBadAnswer(f'回答不是 JSON：{str(text)[:60]}')
    return validate(purpose, obj)


def list_models(cfg, timeout=5):
    """服务上有哪些模型（检查环境用）。"""
    if cfg['llm'].get('api', 'ollama') == 'openai':
        data = json.loads(http_open(_endpoint(cfg, '/models'), timeout=timeout).read())
        return {m.get('id') for m in data.get('data', [])}
    data = json.loads(http_open(_endpoint(cfg, '/api/tags'), timeout=timeout).read())
    return {m.get('name') for m in data.get('models', [])}


def backend_name(cfg):
    return 'Ollama' if cfg['llm'].get('api', 'ollama') == 'ollama' else 'OpenAI 兼容接口'
