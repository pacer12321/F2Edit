"""Rewrite a short instruction into the full-reference prompt format that H3 Ref2VA expects.

The writer is H3's own Qwen3-VL text encoder, run with vLLM. It sees four frames of the first chunk and the instruction. The answer
is checked against the format and the explicit requirements of the instruction, and rewritten at most twice.
"""
import base64
import re

import cv2
import numpy as np

SECTIONS = ['subject_definitions', 'summary', 'retention_analysis', 'detailed_description', 'overall_soundscape', 'non_diegetic_music']
MARKERS = {'fully_preserved', 'partially_preserved', 'attribute_transfer', 'weak_reference'}
INSTR = """The images above are 4 frames, in time order, of the source video <Video 1>. Rewrite the editing request below into the MiniMax H3 full-reference prompt for a VIDEO EDITING task. The target video is <Video 1> after the requested edit.

Output exactly these six sections in this order, each starting on its own line with the section name and a colon:
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:

Reference labels: a <Subject N> label is ONLY for visible content taken from <Video 1> that still appears in the target video, either unchanged or kept but modified by the edit. Anything the edit adds does not come from <Video 1>, so it gets NO label: describe it in plain words in summary and detailed_description. Anything the edit removes is not in the target video, so it gets NO label either.

Rules for each section:
- subject_definitions: one line per label. The first line is exactly "<Video 1> is the source video for the target video edit." Then "<Subject N> is the ... in <Video 1>, ..." for each person, animal, object or environment of <Video 1> that remains in the target video, described as it looks in <Video 1> before the edit, with its main visible features. Never define something the edit adds or removes.
- summary: one short paragraph that begins exactly with "[video editing] The target video is an edited version of <Video 1>." Then state the requested change concretely (name exactly what is added, removed, moved or changed) and say what stays the same. Use only labels already defined.
- retention_analysis: one line per defined label and nothing else, with only these markers: "<Subject N> (appears in [Shot 1]): fully_preserved - ..." (unchanged) or "partially_preserved - ..." (kept but changed by the edit; say exactly what changes), and "<Video 1> (source video editing): fully_preserved - ..." naming the kept camera framing, camera motion, setting and lighting.
- detailed_description: first ONE sentence fixing the visual style of the target video, then "[Shot 1]" and a detailed description (120-250 words) of the final target video in playback order: composition, each subject with its label at first appearance, positions, actions, environment, lighting and camera movement. Describe the edited content concretely as it looks in the final video. The edited state is present from the first frame to the last; do not invent a gradual change unless the request asks for one. Things that are visible only in some frames (entering, leaving, partly visible at the edge) are described with when and where they appear. An added object is a solid, clearly visible object of normal opacity and brightness unless the request itself asks for it to be translucent, faint or glowing. For a removal, describe only what is visible in the final video: do not name, hint at or refer to the removed thing in this section (no "where it was", "previously", "no longer"), and describe that area simply as the background or surface that is there.
  Style sentence: ONLY if the request changes the overall visual or art style, write "The target video is in <the exact style name from the request> style." and describe every subject in that style. Otherwise write "The target video is in the same visual style as <Video 1>, <a short phrase naming that style as seen in the frames, for example realistic photographic footage, 3D animation, 2D cartoon animation or a screen recording>."
- overall_soundscape: the source video has no audio track; write "N/A".
- non_diegetic_music: write "N/A".

General rules: carry over every explicit requirement of the request exactly (objects, their number, colours, materials, quoted text verbatim, position, direction, size, pose, action, style names); do not weaken or drop any of them. Use only what is visible in the frames or stated in the request; keep unknown details generic and do not invent brands, text or extra objects. Write in English. No dialogue.

Editing request: "{ins}"
"""
NUMS = r'\b(\d+(?:\.\d+)?|two|three|four|five|six|seven|eight|nine|ten|twice|half|double|triple)\b'
STYLE_WORDS = r'\b(?:vector|ghibli|irasutoya|jojo|chibi|anime|cartoon|watercolou?r|oil[- ]painting|pixel[- ]art|sketch|comic|claymation|ukiyo-e|cyberpunk|impressionist|lego|snoopy|macaron|poly|fabric|paper[- ]cutting)\b'
PREP = r'\b(?:from|near|on|in|at|above|below|behind|across|over|under|with|that|which|who|beside|next|around|between|along|to|toward|towards|into|onto|of|off|inside|outside|against|throughout|while)\b'
STOP = {'the', 'a', 'an', 'all', 'any', 'and', 'small', 'large', 'tiny', 'single', 'little', 'big', 'faint', 'soft'}
NEWREM = r'\b(?:added|introduced|removed|newly|not present in|absent from|new element|new object)\b'
GENERIC = {'light', 'lights', 'effect', 'effects', 'object', 'objects', 'item', 'items', 'thing', 'element', 'shape', 'mark', 'spot', 'line', 'lines', 'text'}
SUBJ_LINE = re.compile(r'^\s*\**\s*(<Subject \d+>)', re.M)


def sections(text):
    pos = []
    for s in SECTIONS:
        m = re.search(r'(?im)^\s*\**' + s + r'\**\s*:', text)
        pos.append((m.start(), m.end()) if m else None)
    if any(p is None for p in pos):
        return None
    if [p[0] for p in pos] != sorted(p[0] for p in pos):
        return None
    out = {}
    for i, s in enumerate(SECTIONS):
        end = pos[i + 1][0] if i + 1 < len(pos) else len(text)
        out[s] = text[pos[i][1]:end].strip()
    return out


def requirements(r):
    if r['kind'] == 'delete':
        return []
    ins = r['instruction']
    req = [q for q in re.findall(r'"([^"]{1,60})"', ins)]
    req += re.findall(r"(?:reads?|reading|says?|saying|words?|text|written|labell?ed|titled)\s+'([^']{1,60})'", ins, flags=re.I)
    req += sorted(set(m.lower() for m in re.findall(NUMS, ins, flags=re.I)))
    return req


def removed_head(ins):
    """Head noun of the removed thing: 'Remove the small, floating feather drifting slowly from ...' -> 'feather'."""
    m = re.search(r'\b(?:remove|delete|erase|eliminate|get rid of|take away|take out)\b\s+(.*)', ins.lower())
    if not m:
        return None
    chunk = re.split(PREP + r'|[.;]', m.group(1))[0]
    words = [w.strip("'\"") for w in re.findall(r"[a-z'\"-]+", chunk)]
    words = [w for w in words if w and w not in STOP]
    for i in range(1, len(words)):           # 'seagull flying low' -> cut at the participle after the noun
        if words[i].endswith('ing'):
            words = words[:i]
            break
    while words and (words[-1].endswith('ly') or words[-1].endswith('ing')):
        words.pop()
    if not words:
        return None
    w = words[-1].split("'")[-1] or words[-1]
    if w in GENERIC and len(words) > 1:
        return words[-2] + ' ' + w
    return w if len(w) >= 3 else None


HINT = re.compile(r'\b(?:previously|formerly|no longer|used to|removed|removal|erased|absence|once (?:was|stood|floated|hung)|'
                  r'where (?:the|a|an) [^.;,]{1,40}? (?:was|were|had been)|(?:was|were) once)\b', re.I)


def body_sentences(dd):
    head, _, body = dd.partition('[Shot 1]')
    return head + '[Shot 1]', re.split(r'(?<=[.!?])\s+', body.strip())


def delete_mentions(r, dd):
    """Sentences of the [Shot 1] body that name or hint at the removed thing."""
    h = removed_head(r['instruction'])
    pat = re.compile(r'\b' + re.escape(h.rstrip('s')) + r'(?:s|es)?\b', re.I) if h else None
    return [s for s in body_sentences(dd)[1] if HINT.search(s) or (pat and pat.search(s))]


def postfix_delete(r, text):
    """Last resort after the rewrites: drop the body sentences that still mention the removed thing."""
    sec = sections(text)
    if sec is None:
        return text, []
    dd = sec['detailed_description']
    bad = delete_mentions(r, dd)
    head, sents = body_sentences(dd)
    keep = [s for s in sents if s not in bad]
    if not bad or len(keep) < 5:
        return text, []
    return text.replace(dd, head + ' ' + ' '.join(keep)), bad


def renumber(text):
    """<Subject N> labels numbered 1..K in order of definition (a rewrite can leave gaps such as 1, 3, 4)."""
    sec = sections(text)
    if sec is None:
        return text
    order = []
    for n in re.findall(r'<Subject (\d+)>', sec['subject_definitions']):
        if n not in order:
            order.append(n)
    mp = {n: str(i + 1) for i, n in enumerate(order)}
    if all(k == v for k, v in mp.items()):
        return text
    return re.sub(r'<Subject (\d+)>', lambda m: f'<Subject {mp.get(m.group(1), m.group(1))}>', text)


def replace_bigrams(ins):
    """Content bigrams of the NEW look in a replace request ('... to a deep burgundy sweater' -> ('deep','burgundy'), ...)."""
    m = re.search(r'\b(?:with|into|to)\s+(?:an?\s+|the\s+|some\s+)?([^.;]+)', ins.lower())
    if not m:
        return []
    ws = [w for w in re.findall(r"[a-z'-]{3,}", m.group(1)) if w not in STOP and w not in {'with', 'that', 'which'}]
    return [(a, b) for a, b in zip(ws, ws[1:])]


def check(r, text):
    miss = []
    sec = sections(text)
    if sec is None:
        return ['all six sections, each on its own line with its name and a colon, in the given order']
    sd, ra, dd = sec['subject_definitions'], sec['retention_analysis'], sec['detailed_description']
    if '<Video 1>' not in sd:
        miss.append('subject_definitions must define <Video 1> as the source video')
    if not re.match(r'\[video editing[^\]]*\]\s*The target video is an edited version of <Video 1>', sec['summary']):
        miss.append('summary must begin with "[video editing] The target video is an edited version of <Video 1>."')
    # official markers only, one per retention line
    lines = [l for l in ra.splitlines() if re.match(r'\s*\**\s*<(?:Subject|Video) \d+>', l)]
    if not lines:
        miss.append('retention_analysis lines with fully_preserved / partially_preserved markers')
    mks = [re.search(r'\)\s*:\s*\**\s*([A-Za-z_]+)', l) for l in lines]
    bad_mk = sorted({m.group(1) if m else '(none)' for m in mks if not m or m.group(1) not in MARKERS})
    if bad_mk:
        miss.append('use only the markers fully_preserved / partially_preserved / attribute_transfer / weak_reference (found ' + ', '.join(bad_mk) + ')')
    # added / removed content must not carry a <Subject N> label
    bad = set()
    for l in sd.splitlines():
        m = SUBJ_LINE.match(l)
        if m and re.search(NEWREM, l, re.I):
            bad.add(m.group(1))
    for l in ra.splitlines():
        m = SUBJ_LINE.match(l)
        if not m:
            continue
        body = l.split(' - ', 1)[1] if ' - ' in l else ''
        mk = re.search(r'\)\s*:\s*\**\s*([A-Za-z_]+)', l)
        if mk and re.search(r'remov|delet|introduc|added|new', mk.group(1), re.I):
            bad.add(m.group(1))
        if re.match(r'\s*(?:newly\s+)?(?:added|introduced|removed|not present)\b', body, re.I):
            bad.add(m.group(1))
        mm = re.match(r'\s*(?:the\s+)?([^.;]{0,110}?)\b(?:is|are|was|were|has been|have been)\s+(?:now\s+)?(?:newly\s+|completely\s+|entirely\s+)?'
                      r'(?:added|introduced|removed|no longer (?:present|visible|in))\b', body, re.I)
        if mm and not re.search(r'\b(?:but|while|where|although|however|remains?|unchanged|preserved|still)\b', mm.group(1), re.I):
            bad.add(m.group(1))
    if bad:
        miss.append(', '.join(sorted(bad)) + ': content the edit adds or removes must not have a <Subject N> label; delete that label everywhere and describe added content in plain words')
    used, defined = set(re.findall(r'<Subject \d+>', text)), set(re.findall(r'<Subject \d+>', sd))
    if used - defined:
        miss.append('labels used but not defined in subject_definitions: ' + ', '.join(sorted(used - defined)))
    if '[Shot 1]' not in dd:
        miss.append('detailed_description must contain [Shot 1]')
    first = dd.split('[Shot 1]')[0].strip().lower()
    if r['kind'] == 'style':
        key = r['sub'].lower().replace('3d ', '').split()[0]
        if key not in first:
            miss.append(f'style sentence before [Shot 1] must name the "{r["sub"]}" style')
    elif '<video 1>' not in first:
        miss.append('this is not a style edit: the style sentence must say the target video is in the same visual style as <Video 1>')
    if r['kind'] == 'delete':
        bad_s = delete_mentions(r, dd)
        if bad_s:
            miss.append('detailed_description must not mention or hint at the removed thing (no "where it was", "previously", "no longer"): '
                        + ' | '.join(s[:80] for s in bad_s[:2]))
    if r['kind'] == 'replace':
        hit = [f'{a} {b}' for a, b in replace_bigrams(r['instruction']) if f'{a} {b}' in sd.lower()]
        if hit:
            miss.append(f'subject_definitions must describe subjects as they look in <Video 1> before the edit (found the new look "{hit[0]}")')
    if r.get('sub') in ('shape', 'move') and not re.search(r'\b(?:gradual|slowly|begin|start|over time|progressive)', r['instruction'], re.I):
        g = re.search(r'\b(?:begins?|starts?) to\b|\bgradually\b', dd, re.I)
        if g:
            miss.append(f'the edited state is present from the first frame; do not invent a gradual change ("{g.group(0)}")')
    n = len(dd.split())
    if n < 80 or n > 380:
        miss.append(f'detailed_description of 120-250 words (now {n})')
    low = text.lower()
    miss += [f'requirement "{q}" carried verbatim' for q in requirements(r) if q.lower() not in low]
    if not dd.rstrip().endswith(('.', '!', '"', '”')):
        miss.append('complete final sentence in detailed_description')
    return miss


def _image(frame):
    ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpg.tobytes()).decode()}}


def write_prompt(text_encoder, frames, instruction, kind='move', style='', gpus=2):
    """frames: uint8 RGB of the first chunk. Returns the prompt and the checks it still fails."""
    from vllm import LLM, SamplingParams
    r = dict(instruction=instruction, kind=kind, sub=style or 'action')
    llm = LLM(model=str(text_encoder), dtype='bfloat16', max_model_len=12288, gpu_memory_utilization=0.58, tensor_parallel_size=gpus,
              enforce_eager=True, limit_mm_per_prompt={'image': 4}, seed=0)
    greedy = SamplingParams(temperature=0.0, max_tokens=1500)
    keys = np.linspace(0, len(frames) - 1, 4).round().astype(int)
    content = ([{'type': 'text', 'text': 'Frames of <Video 1> (source video), in time order:'}] + [_image(frames[k]) for k in keys]
               + [{'type': 'text', 'text': INSTR.format(ins=instruction)}])

    def ask(extra=()):
        out = llm.chat([[{'role': 'user', 'content': content + list(extra)}]], greedy, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
        return out[0].outputs[0].text.split('</think>')[-1].strip()

    text = ask()
    miss = check(r, text)
    for _ in range(2):
        if not miss:
            break
        new = ask([{'type': 'text', 'text': 'Your previous answer was:\n' + text + '\nProblems: ' + '; '.join(miss)
                    + '. Rewrite the whole answer with all six sections, following every rule and fixing these problems.'}])
        new_miss = check(r, new)
        if len(new_miss) <= len(miss):
            text, miss = new, new_miss
    if miss and kind == 'delete':
        shorter, dropped = postfix_delete(r, text)
        if dropped:
            text, miss = shorter, check(r, shorter)
    return renumber(text), miss
