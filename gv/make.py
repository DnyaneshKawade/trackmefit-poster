# Temporary voice test: every ready-made Gemini voice reads one line.
import base64, json, os, re, subprocess, time, urllib.error, urllib.request
VOICES = 'Puck Fenrir Sadachbia Achird Zubenelgenubi Laomedeia Charon Kore Zephyr Leda Orus Aoede Callirrhoe Autonoe Enceladus Iapetus Umbriel Algieba Despina Erinome Algenib Rasalgethi Achernar Alnilam Schedar Gacrux Pulcherrima Vindemiatrix Sadaltager Sulafat'.split()
TEXT = '15 जनवरी को बंटी जिम से गायब! बोला, आज तो रिकवरी डे है। बल्ली हँस पड़ा। भाई, पूरी जनवरी रिकवरी में ही जाएगी क्या? तो बताओ, जीता कौन?'
STYLE = 'Lively Indian storyteller telling a funny story to friends, natural everyday Hindi, warm, expressive and quick'
MODELS = ['gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts']
os.makedirs('gv/out', exist_ok=True)
done, start = {}, time.time()

def ask(model, voice):
    body = {'model': model,
            'input': [{'type': 'user_input', 'content': [{'type': 'text', 'text': TEXT, 'annotations': [{'type': 'speech_metadata', 'style': STYLE}]}]}],
            'response_format': {'type': 'audio'},
            'generation_config': {'speech_config': [{'voice': voice}]}}
    r = urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/interactions', json.dumps(body).encode(),
                               {'x-goog-api-key': os.environ['GEMINI_API_KEY'], 'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=120))
    a = [c for s in d['steps'] if s.get('type') == 'model_output' for c in s['content'] if c.get('type') == 'audio']
    return base64.b64decode(a[-1]['data'])

mi = 0
for v in VOICES:
    tries = 0
    while mi < len(MODELS) and tries < 4 and time.time() - start < 1200:
        tries += 1
        try:
            wav = ask(MODELS[mi], v)
            open('/tmp/a.wav', 'wb').write(wav)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', '/tmp/a.wav', '-af', 'loudnorm=I=-16:TP=-1.5', '-ar', '44100', '-b:a', '80k', f'gv/out/{v}.mp3'], check=True)
            done[v] = MODELS[mi]; print(v, MODELS[mi], 'ok', len(wav), flush=True); time.sleep(6); break
        except urllib.error.HTTPError as e:
            m = e.read().decode(errors='replace')[:700]
            print(v, MODELS[mi], e.code, re.sub(r'\s+', ' ', m), flush=True)
            if e.code == 429 and re.search(r'per.?day|PerDay', m): mi += 1; tries = 0; continue
            if e.code in (400, 401, 403, 404): break
            time.sleep(25)
        except Exception as e:
            print(v, type(e).__name__, str(e)[:200], flush=True); time.sleep(5)
    if v == VOICES[0] and not done: break
json.dump(done, open('gv/out/done.json', 'w'))
