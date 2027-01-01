# Temporary listening test: Chatterbox speaks two new lines from each sample voice.
import json, os, sys, time, librosa, numpy as np, soundfile as sf, torch
part, n = int(sys.argv[1]), int(sys.argv[2])
V = 'Puck Fenrir Sadachbia Achird Zubenelgenubi Charon Orus Enceladus Iapetus Umbriel Algieba'.split()
T = {'maza': 'बल्ली ने पहले ही दिन सौ पुश-अप मार दिए! अगले दिन बेचारा टूथब्रश भी नहीं उठा पाया।',
     'samjhana': 'रिसर्च में लोगों को तीन टीमों में बाँटा गया। कसरत सबकी एक जैसी थी, बस सेट अलग थे।'}
_l = torch.load; torch.load = lambda *a, **k: _l(*a, **{**k, 'map_location': 'cpu'})
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
m = ChatterboxMultilingualTTS.from_pretrained(device=torch.device('cpu'))
os.makedirs('out', exist_ok=True)
def emb(x, sr): 
    e = m.ve.embeds_from_wavs([librosa.resample(x, orig_sr=sr, target_sr=16000)], sample_rate=16000).mean(0); return e / np.linalg.norm(e)
ref = {v: librosa.load(f'../gv/out/{v}.mp3', sr=24000)[0] for v in V}
E = {v: emb(ref[v], 24000) for v in V}
for i, v in enumerate(V):
    if i % n != part: continue
    sf.write('r.wav', ref[v], 24000)
    for k, t in T.items():
        torch.manual_seed(7); s = time.time()
        y = m.generate(t, language_id='hi', audio_prompt_path='r.wav', exaggeration=0.7, cfg_weight=0.4).squeeze().cpu().numpy()
        sf.write(f'out/{v}-{k}.wav', y, m.sr); e = emb(y, m.sr)
        sim = {w: round(float(e @ E[w]), 3) for w in V}
        r = {'voice': v, 'line': k, 'audio_s': round(len(y) / m.sr, 2), 'work_s': round(time.time() - s, 1), 'same': sim[v], 'closest': max(sim, key=sim.get), 'sim': sim}
        json.dump(r, open(f'out/{v}-{k}.json', 'w')); print(r, flush=True)
