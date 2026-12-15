import csv, random, json, os, re, math
from collections import Counter, defaultdict

random.seed(1)
real = ["government announces new education policy for schools","scientists publish study on climate change in journal","central bank keeps interest rates unchanged","city council approves budget for road repair","health ministry releases vaccination report","university researchers develop water purification method","election commission announces poll schedule","weather department forecasts rainfall in coastal districts","stock market closes higher after earnings","railways adds extra trains for festival"]
fake = ["celebrity cured disease with magic drink doctors hate","aliens landed in village government hiding proof","miracle pill lose weight overnight without diet","actor arrested in secret scandal exposed share","phone signal spreads virus warn everyone","lottery secret trick banks dont want you know","prophecy predicts world end next week","juice makes you live forever guaranteed","secret society controls weather hidden machine","man grows wings after eating fruit viral"]
rb = " Officials confirmed in press statement. Report data verified by experts after review."
fb = " You wont believe share before deleted. Truth hidden shocking secret viral."
rows=[]
for i in range(400):
    t=random.choice(real); rows.append([t.title(), t+rb+f" Report {i}.",1])
    t=random.choice(fake); rows.append([t.title(), t+fb+f" Viral {i}.",0])
random.shuffle(rows)
os.makedirs("data",exist_ok=True); os.makedirs("model",exist_ok=True)
with open("data/dataset.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["title","text","label"]); w.writerows(rows)

def words(s): return re.findall(r"[a-z]+", s.lower())
# 80/20 split
test=rows[:160]; train=rows[160:]
counts={0:Counter(),1:Counter()}; totals={0:0,1:0}; docs={0:0,1:0}
for title,text,label in train:
    docs[label]+=1
    for w in words(title+" "+text):
        counts[label][w]+=1; totals[label]+=1
vocab=set(counts[0])|set(counts[1])
model={"counts":{str(k):dict(v) for k,v in counts.items()},"totals":totals,"docs":docs,"vocab_size":len(vocab)}

def predict(s):
    scores={}
    for label in [0,1]:
        score=math.log(docs[label]/len(train))
        for w in words(s):
            score+=math.log((counts[label][w]+1)/(totals[label]+len(vocab)))
        scores[label]=score
    return 1 if scores[1]>scores[0] else 0

correct=sum(1 for t,x,l in test if predict(t+" "+x)==l)
acc=round(correct/len(test)*100,2)
json.dump(model,open("model/model.json","w"))
json.dump({"accuracy":acc,"total":len(rows),"fake":400,"real":400},open("model/stats.json","w"))
print("Dataset created:",len(rows))
print("Accuracy:",acc,"%")
print("Model saved to model/model.json")