"""LLM ablation G1-G4 (Section 4.4.1) built with LangGraph, as described in Sections 3.3-3.4.

G1  single call, no fixed context      (role + 3-part output format only)
G2  single call, fixed context C_fixed (= system prompt released in bertscore_evaluation.ipynb)
G3  two stages, no fixed context       (Decision Reasoning -> Suggestion Generation)
G4  two stages, fixed context          (proposed)
Each config can be run with a second model (--model2) for G2 and G4.

Usage:
  python run_ablation.py cases.json fixed_context.txt out.jsonl --dry-run           # prints prompts, no API calls
  OPENAI_API_KEY=... python run_ablation.py cases.json fixed_context.txt out.jsonl --model gpt-4o-mini --model2 gpt-4o
Records tokens and latency per call; resumes if out.jsonl already has rows.

--provider openai | groq | ollama (local open-weight model, no key); --configs runs a subset. The API key is read from the
environment variable only. The run waits and retries on rate limits; <think> blocks are removed from the answer.
"""
import sys, json, time, re, argparse, os, datetime
from typing import TypedDict
from langgraph.graph import StateGraph, END

ap = argparse.ArgumentParser()
ap.add_argument('cases'); ap.add_argument('fixed'); ap.add_argument('out')
ap.add_argument('--model', default='gpt-4o-mini'); ap.add_argument('--model2', default=None)
ap.add_argument('--temperature', type=float, default=0.3); ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--only', default=None, help='comma list of case_ids')
ap.add_argument('--provider', default='openai', choices=['openai', 'groq', 'ollama'])
ap.add_argument('--configs', default=None, help='e.g. G2,G4 (default: all)')
a = ap.parse_args()
C_FIXED = open(a.fixed, encoding='utf-8').read()
PROVIDERS = {'openai': (None, 'OPENAI_API_KEY'), 'groq': ('https://api.groq.com/openai/v1', 'GROQ_API_KEY'),
             'ollama': ('http://localhost:11434/v1', None)}   # local open-weight model, no key
STATUS = os.path.splitext(a.out)[0] + '_status.json'
stat = dict(started=datetime.datetime.now().isoformat(timespec='seconds'), model=a.model, provider=a.provider,
            calls=0, prompt_tokens=0, completion_tokens=0, retries=0, waiting_until=None, last_error=None,
            state='running', current=None, total=None, done=0)


def save_status(**kw):
    stat.update(kw, updated=datetime.datetime.now().isoformat(timespec='seconds'))
    if not a.dry_run:
        tmp = STATUS + '.tmp'
        json.dump(stat, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        os.replace(tmp, STATUS)


def api_key(name):
    if name is None:   # local server (ollama) needs no key
        return 'ollama'
    k = os.environ.get(name)
    if not k:
        raise SystemExit(f'{name} is not set')
    return k


ROLE = '你是一位負責辦公大樓能源管理的節電顧問。你會收到一棟辦公建築的用電分析結果，並提出節能建議。'
FORMAT = '【輸出格式】\n1. 異常診斷說明（1-2句話）\n2. 建議行動（2-4項）\n3. 參考效益'
SYS_NO_CTX = ROLE + '\n\n' + FORMAT

def user_prompt(c):
    head = f"【建築資訊】\n建築代號：{c['building_id']}\n所在場站：{c['site_id']}\n建築樓地板面積：{c['sqm']:.1f} 平方公尺\n電表類型：整棟電力（electricity）\n\n"
    if c['type'] == 'schedule':
        return head + (f"【異常分析結果】\n異常類型：時段違常（Schedule Deviation）\n時間：{c['timestamp']}（{'假日' if c['is_weekend'] else '平日'}）\n"
                       f"用電強度：{c['load_intensity']:.4f}\n該建築離峰時段基線：{c['baseline']:.4f}\n"
                       f"說明：本時段屬於離峰時間，用電強度高於該建築自身離峰基線約{(c['ratio']-1)*100:.0f}%。\n\n請依照上述資訊，產生節能建議。")
    if c['type'] == 'peer':
        return head + (f"【異常分析結果】\n異常類型：同儕落後（Peer Benchmarking）\n本建築用電強度指標（EUI）：{c['EUI']:.1f}（訓練期間累積）\n"
                       f"百分位排名：位居同儕組第{c['percentile']*100:.1f}百分位\n說明：本建築用電強度持續高於同規模同場站建築，非單一時間點異常，而是長期普遍偏高。\n\n請依照上述資訊，產生節能建議。")
    if c['type'] == 'interval':
        return head + (f"【異常分析結果】\n異常類型：預測區間超出（Prediction Interval Exceedance）\n時間：{c['timestamp']}\n用電強度：{c['load_intensity']:.4f}\n"
                       f"模型 80% 預測區間：{c['q10']:.4f}–{c['q90']:.4f}\n\n請依照上述資訊，產生節能建議。")
    return head + (f"【分析結果】\n異常類型：無（預測區間超出、時段違常、同儕落後三條規則皆未觸發）\n時間：{c['timestamp']}（{'假日' if c['is_weekend'] else '平日'}）\n"
                   f"用電強度：{c['load_intensity']:.4f}\n\n本時段用電正常，請提供預防性維護與長期能效改善建議。")

STAGE1 = ('【決策推理節點】請根據上述用電分析結果，判斷可能原因，並為下一個節點撰寫一段情境指令。'
          '不要重新判斷是否為異常或異常類型，只做原因解釋與指令撰寫。請只輸出 JSON：'
          '{"rationale": "可能原因的說明", "instruction": "給建議生成節點的完整指令，需包含建築、異常類型與數值證據"}')

class S(TypedDict, total=False):
    case: dict; use_ctx: bool; model: str; rationale: str; instruction: str; output: str; calls: list

client = None
def chat(model, system, user, json_mode=False):
    if a.dry_run:
        print('=' * 30, model, '| SYSTEM', len(system), 'chars\n', system[:300], '...\n--- USER\n', user, flush=True)
        return ('{"rationale": "(dry run)", "instruction": "(dry run)"}' if json_mode else '(dry run)'), dict(prompt_tokens=0, completion_tokens=0, seconds=0)
    global client
    import openai
    if client is None:
        base, env = PROVIDERS[a.provider]
        client = openai.OpenAI(api_key=api_key(env), base_url=base, max_retries=0, timeout=300)
    msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    use_json, attempt = json_mode, 0
    while True:
        t = time.time()
        try:
            kw = dict(response_format={'type': 'json_object'}) if use_json else {}
            if a.provider == 'ollama':   # answer directly like gpt-4o-mini (Qwen3 thinking off); <think> is also stripped below
                kw['extra_body'] = {'think': False}
            r = client.chat.completions.create(model=model, temperature=a.temperature, messages=msgs, **kw)
            text = re.sub(r'<think>.*?</think>', '', r.choices[0].message.content or '', flags=re.S).strip()
            if text:
                break
            err, wait = 'empty answer', 10
        except openai.RateLimitError as e:
            ra = e.response.headers.get('retry-after') if e.response is not None else None
            err = 'rate limit: ' + str(e)[:160]
            wait = max(float(ra), 5) + 2 if ra else min(60 * 2 ** attempt, 1800)
        except openai.BadRequestError as e:
            if use_json:   # JSON mode rejected (e.g. json_validate_failed): ask again as plain text; parsed leniently below
                use_json = False; save_status(last_error='json mode off: ' + str(e)[:160]); continue
            raise
        except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            err, wait = f'{type(e).__name__}: {str(e)[:160]}', min(30 * 2 ** attempt, 900)
        attempt += 1
        until = (datetime.datetime.now() + datetime.timedelta(seconds=wait)).isoformat(timespec='seconds')
        save_status(retries=stat['retries'] + 1, waiting_until=until, last_error=err)
        print(f'  wait {wait:.0f}s ({err[:80]})', flush=True)
        time.sleep(wait)
    u = r.usage
    det = getattr(u, 'completion_tokens_details', None)
    info = dict(prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens, seconds=time.time() - t,
                model_snapshot=r.model, reasoning_tokens=getattr(det, 'reasoning_tokens', None) if det else None)
    save_status(calls=stat['calls'] + 1, prompt_tokens=stat['prompt_tokens'] + u.prompt_tokens,
                completion_tokens=stat['completion_tokens'] + u.completion_tokens, waiting_until=None)
    return text, info

def parse_stage1(out):
    try:
        j = json.loads(out)
    except Exception:
        m = re.search(r'\{.*\}', out, flags=re.S)
        try:
            j = json.loads(m.group(0)) if m else {}
        except Exception:
            j = {}
    rat, ins = j.get('rationale', ''), j.get('instruction', '')
    return (rat or out), (ins or out)

def single(s: S):
    sysmsg = C_FIXED if s['use_ctx'] else SYS_NO_CTX
    out, info = chat(s['model'], sysmsg, user_prompt(s['case']))
    return {'output': out, 'calls': [info]}

def reasoning(s: S):
    sysmsg = (C_FIXED if s['use_ctx'] else SYS_NO_CTX) + '\n\n' + STAGE1
    out, info = chat(s['model'], sysmsg, user_prompt(s['case']), json_mode=True)
    rat, ins = parse_stage1(out)
    return {'rationale': rat, 'instruction': ins, 'calls': [info]}

def suggestion(s: S):
    sysmsg = C_FIXED if s['use_ctx'] else SYS_NO_CTX
    out, info = chat(s['model'], sysmsg, s['instruction'])
    return {'output': out, 'calls': s['calls'] + [info]}

g1 = StateGraph(S); g1.add_node('suggestion_generation', single); g1.set_entry_point('suggestion_generation'); g1.add_edge('suggestion_generation', END)
SINGLE = g1.compile()
g2 = StateGraph(S); g2.add_node('decision_reasoning', reasoning); g2.add_node('suggestion_generation', suggestion)
g2.set_entry_point('decision_reasoning'); g2.add_edge('decision_reasoning', 'suggestion_generation'); g2.add_edge('suggestion_generation', END)
TWO = g2.compile()

ALLOWED = {'6%', '30%', '4.1%', '15%', '30-40%', '16%', '60-80%'}
def cited_numbers(text):
    sec = text.split('3.', 1)[-1] if '3.' in text else text
    return sorted(set(m.replace('–', '-').replace('～', '-').replace('~', '-').replace(' ', '') for m in re.findall(r'\d+(?:\.\d+)?\s*(?:[-–~～]\s*\d+(?:\.\d+)?)?\s*%', sec)))

CONFIGS = [('G1', 'single', False, a.model), ('G2', 'single', True, a.model), ('G3', 'two', False, a.model), ('G4', 'two', True, a.model)]
if a.model2:
    CONFIGS += [('G2', 'single', True, a.model2), ('G4', 'two', True, a.model2)]
if a.configs:
    CONFIGS = [c for c in CONFIGS if c[0] in a.configs.split(',')]
cases = json.load(open(a.cases, encoding='utf-8'))
if a.only: cases = [c for c in cases if c['case_id'] in a.only.split(',')]
done = set()
if os.path.exists(a.out) and not a.dry_run:
    for line in open(a.out, encoding='utf-8'):
        r = json.loads(line); done.add((r['case_id'], r['config'], r['model']))
todo = [(c, cfg) for c in cases for cfg in CONFIGS if (c['case_id'], cfg[0], cfg[3]) not in done]
save_status(total=len(cases) * len(CONFIGS), done=len(cases) * len(CONFIGS) - len(todo))
fo = None if a.dry_run else open(a.out, 'a', encoding='utf-8')
for c, (name, kind, ctx, model) in todo:
    save_status(current=f"{c['case_id']} {name}")
    st = (SINGLE if kind == 'single' else TWO).invoke({'case': c, 'use_ctx': ctx, 'model': model})
    nums = cited_numbers(st['output'])
    rec = dict(case_id=c['case_id'], case_type=c['type'], config=name, model=model, stages=kind, fixed_context=ctx,
               rationale=st.get('rationale'), instruction=st.get('instruction'), output=st['output'], calls=st['calls'],
               tokens=sum(x.get('prompt_tokens', 0) + x.get('completion_tokens', 0) for x in st['calls']),
               seconds=sum(x.get('seconds', 0) for x in st['calls']),
               cited_percentages=nums, citation_violations=[n for n in nums if n not in ALLOWED])
    if fo: fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); fo.flush()
    save_status(done=stat['done'] + 1)
    print(c['case_id'], name, model, rec['tokens'], 'tok', flush=True)
    if a.dry_run: break
save_status(state='finished', current=None)
