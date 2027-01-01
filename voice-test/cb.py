import time,re,torch,numpy as np,soundfile as sf
torch.set_num_threads(4)
_l=torch.load
torch.load=lambda *a,**k:_l(*a,**{**k,'map_location':'cpu'})
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
t=time.time();m=ChatterboxMultilingualTTS.from_pretrained(device=torch.device("cpu"));print('load',round(time.time()-t,1),flush=True)
src=open('bench.py',encoding='utf-8').read();L=eval(re.search(r'^L=(\[.*\])$',src,re.M).group(1))[:4]
out=[];T=0
m.prepare_conditionals('ref.wav') if hasattr(m,'prepare_conditionals') else None
for x in L:
  t=time.time();w=m.generate(x,language_id='hi',audio_prompt_path=None);e=time.time()-t;T+=e
  s=w.squeeze().cpu().numpy();print(round(len(s)/m.sr,2),'s audio in',round(e,1),flush=True);out+=[s,np.zeros(int(.25*m.sr),'float32')]
y=np.concatenate(out);sf.write('cb.wav',y,m.sr);print('CHATTERBOX audio',round(len(y)/m.sr,1),'gen',round(T,1),'x realtime',round(len(y)/m.sr/T,2))
