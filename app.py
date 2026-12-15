from flask import Flask, render_template, request
import json, os, re, math, urllib.request
from datetime import datetime
app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE,'model','model.json')) as f: model = json.load(f)
with open(os.path.join(BASE,'model','stats.json')) as f: stats = json.load(f)
HISTORY = os.path.join(BASE,'history.json')

def load_history():
    if os.path.exists(HISTORY):
        with open(HISTORY) as f: return json.load(f)
    return []

def save_history(mode,text,result,confidence):
    h=load_history()
    h.insert(0,{"time":datetime.now().strftime("%d-%m %H:%M"),"mode":mode,"text":text[:90],"result":result,"confidence":confidence})
    with open(HISTORY,'w') as f: json.dump(h[:20],f)

def analyze(text):
    words=re.findall(r'[a-z]+',text.lower())
    total_docs=model['docs']['0']+model['docs']['1']
    scores={}
    for label in ['0','1']:
        score=math.log(model['docs'][label]/total_docs)
        denom=model['totals'][label]+model['vocab_size']
        for w in words:
            count=model['counts'][label].get(w,0)
            score+=math.log((count+1)/denom)
        scores[label]=score
    best=max(scores,key=scores.get)
    diff=abs(scores['1']-scores['0'])
    confidence=round(100/(1+math.exp(-diff)),1)
    if confidence>99.9: confidence=99.9
    result='Real News' if best=='1' else 'Fake News'
    risk='Low' if best=='1' else ('High' if confidence>80 else 'Medium')
    reasons=[]
    for w in words:
        if model['counts'][best].get(w,0)>0 and w not in reasons: reasons.append(w)
        if len(reasons)==6: break
    return result,confidence,risk,reasons

def show(mode,text,timeline=None):
    result,confidence,risk,reasons=analyze(text)
    save_history(mode,text,result,confidence)
    return render_template('index.html',stats=stats,history=load_history(),result=result,confidence=confidence,risk=risk,reasons=reasons,input_text=text[:400],mode=mode,timeline=timeline)

@app.route('/')
def home():
    return render_template('index.html',stats=stats,history=load_history(),result=None,confidence=0,risk='',reasons=[],input_text='',mode='',timeline=None)

@app.route('/predict',methods=['POST'])
def predict():
    return show('Text News',request.form.get('title','')+' '+request.form.get('text',''))

@app.route('/video',methods=['POST'])
def video():
    text=request.form.get('transcript',''); words=text.split(); timeline=[]
    if words:
        size=max(1,len(words)//3)
        for i in range(3):
            part=' '.join(words[i*size:(i+1)*size] if i<2 else words[i*size:])
            if part:
                r,c,_,_=analyze(part); timeline.append({"result":r,"confidence":c,"text":part[:70]})
    return show('Video Claim',text,timeline)

@app.route('/url',methods=['POST'])
def url_check():
    link=request.form.get('link','')
    try:
        html=urllib.request.urlopen(link,timeout=8).read().decode('utf-8',errors='ignore')
        text=re.sub(r'\s+',' ',re.sub('<[^<]+?>',' ',html))[:3000]
    except Exception: text=link
    return show('URL News',text)

@app.route('/upload',methods=['POST'])
def upload_check():
    f=request.files.get('file')
    text=f.read().decode('utf-8',errors='ignore') if f else ''
    return show('File Upload',text)

if __name__=='__main__':
    app.run(debug=True)