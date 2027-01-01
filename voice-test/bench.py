import sys,time,numpy as np,soundfile as sf,sherpa_onnx as so
th=int(sys.argv[1]);d='model/'
m=so.OfflineTtsModelConfig(num_threads=th)
m.pocket=so.OfflineTtsPocketModelConfig(lm_flow=d+'lm_flow.int8.onnx',lm_main=d+'lm_main.int8.onnx',encoder=d+'encoder.onnx',decoder=d+'decoder.int8.onnx',text_conditioner=d+'text_conditioner.onnx',vocab_json=d+'vocab.json',token_scores_json=d+'token_scores.json')
t=time.time();tts=so.OfflineTts(so.OfflineTtsConfig(model=m));print('load',round(time.time()-t,1))
ref,sr=sf.read('ref.wav',dtype='float32');print('ref',len(ref)/sr)
L=["क्या आप रोज़ जिम जाते हैं, फिर भी वज़न कम नहीं हो रहा?","असली वजह अक्सर खाना होता है, कसरत नहीं।","एक समोसे में लगभग ढाई सौ कैलोरी होती है, और उसे जलाने के लिए आधा घंटा तेज़ चलना पड़ता है।","इसलिए आज से अपना खाना लिखना शुरू कीजिए।","प्रोटीन हर खाने में रखिए, पानी ज़्यादा पीजिए, और रात को समय पर सोइए।","ट्रैक मी फिट ऐप में अपना खाना और कसरत दोनों लिखिए, और हर हफ्ते अपना फर्क खुद देखिए।"]
out=[];T=0
for x in L:
  c=so.GenerationConfig();c.reference_audio=ref.tolist();c.reference_sample_rate=sr;c.num_steps=2
  t=time.time();a=tts.generate(x,c);e=time.time()-t;T+=e
  s=np.array(a.samples,dtype='float32');print(round(len(s)/a.sample_rate,2),'s audio in',round(e,2));out+=[s,np.zeros(int(.25*a.sample_rate),'float32')]
y=np.concatenate(out);sf.write(f'out_{th}.wav',y,a.sample_rate);d=len(y)/a.sample_rate;print('THREADS',th,'audio',round(d,1),'gen',round(T,1),'x realtime',round(d/T,2))
