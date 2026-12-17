import os
from IPython.display import display
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, average_precision_score, roc_auc_score, precision_recall_curve)
from sklearn.inspection import permutation_importance
zip_name = "C-MAPSS-main.zip"
if not Path(zip_name).exists():
    zip_name = "/mnt/data/C-MAPSS-main.zip"
sensors = [f's{i}' for i in range(1,22)]
with zipfile.ZipFile(zip_name) as z:
    def load(name):
        with z.open(next(x for x in z.namelist() if Path(x).name==name)) as f:
            return pd.read_csv(f, sep=r'\s+', header=None)
    train_raw=load('train_FD001.txt'); test_raw=load('test_FD001.txt'); rul=load('RUL_FD001.txt').iloc[:,0]
print('Ham boyutlar:',train_raw.shape,test_raw.shape)
assert len(rul)==100

def prepare(df, external=False):
    df=df.copy(); df.columns=['motor','cycle','op1','op2','op3']+sensors
    df=df.sort_values(['motor','cycle']).reset_index(drop=True)
    assert not df.isna().any().any() and not df.duplicated(['motor','cycle']).any()
    df['RUL']=df.groupby('motor').cycle.transform('max')-df.cycle
    if external: df['RUL']+=df.motor.map(dict(enumerate(rul,1)))
    df=df[df.RUL>0].copy();df['risk']=(df.RUL<=30).astype(int)
    for s in sensors:
        g=df.groupby('motor')[s];df[s+'_mean10']=g.transform(lambda a:a.rolling(10,min_periods=10).mean());df[s+'_delta9']=df[s]-g.shift(9)
    return df.dropna().reset_index(drop=True)
trainval=prepare(train_raw);test=prepare(test_raw,True)
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(trainval,groups=trainval.motor));train,val=trainval.iloc[a],trainval.iloc[b]
assert not set(train.motor)&set(val.motor)
features=[s for s in sensors+[s+'_mean10' for s in sensors]+[s+'_delta9' for s in sensors] if train[s].nunique()>1]
counts=pd.DataFrame([dict(split=k,rows=len(d),motors=d.motor.nunique(),risk=int(d.risk.sum()),normal=int(len(d)-d.risk.sum())) for k,d in [('train',train),('validation',val),('external_test',test)]])
counts.to_csv('split.csv',index=False);print(counts);print('features',len(features))

models = {'Temel':DummyClassifier(strategy='most_frequent'), 'Lojistik':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced')), 'RF ham':RandomForestClassifier(n_estimators=120,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=2), 'RF pencere':RandomForestClassifier(n_estimators=120,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=2), 'Histogram GB':HistGradientBoostingClassifier(max_iter=120,random_state=42)}
rows=[]; probs={}; thresholds={}; cols_by_model={}
for name,m in models.items():
    cols = [s for s in sensors if s in features] if name=='RF ham' else features
    cols_by_model[name]=cols
    m.fit(train[cols],train.risk)
    vp=m.predict_proba(val[cols])[:,1]
    candidates=np.linspace(.05,.95,19)
    threshold=.5 if name=='Temel' else max(candidates,key=lambda t:f1_score(val.risk,vp>=t,zero_division=0))
    thresholds[name]=threshold
    p=m.predict_proba(test[cols])[:,1]; probs[name]=p
    pred=p>=threshold
    tn,fp,fn,tp=confusion_matrix(test.risk,pred,labels=[0,1]).ravel()
    rows.append(dict(model=name,threshold=threshold,TN=tn,FP=fp,FN=fn,TP=tp,accuracy=accuracy_score(test.risk,pred),precision=precision_score(test.risk,pred,zero_division=0),recall=recall_score(test.risk,pred,zero_division=0),F1=f1_score(test.risk,pred,zero_division=0),AP=average_precision_score(test.risk,p),AUC=roc_auc_score(test.risk,p)))
results=pd.DataFrame(rows); display(results.round(4)); results.to_csv('yeni_sonuclar.csv',index=False)


best=max([k for k in models if k!='Temel'],key=lambda k:f1_score(val.risk,models[k].predict_proba(val[cols_by_model[k]])[:,1]>=thresholds[k],zero_division=0))
print('Doğrulamada seçilen model:',best)
plot=test[['motor','cycle','RUL','risk']].copy(); plot['prob']=probs[best]; plot['alarm']=plot.prob>=thresholds[best]
def save(name):
    plt.tight_layout(); plt.savefig(name+'.png',dpi=180,bbox_inches='tight');  plt.close('all')
# 1: Sensör değişimi: ilk test motoru, eğitim ortalama ve std ile ölçeklenmiş
u=test.loc[test.risk==1,"motor"].min(); d=test[test.motor==u]
ss=[s for s in sensors if s in features][:4]
plt.figure(figsize=(9,4))
for s in ss: plt.plot(d.cycle,(d[s]-train[s].mean())/train[s].std(),label=s)
plt.axvline(d.loc[d.risk==1,'cycle'].min(),ls='--',label='Risk dönemi başlangıcı');plt.xlabel('Çevrim');plt.ylabel('Standardize sensör');plt.legend();save('01_sensor_egilimleri')
# 2: Motor boyunca risk olasılığı
q=plot[plot.motor==u];plt.figure(figsize=(9,4));plt.plot(q.cycle,q.prob,label=best);plt.axhline(thresholds[best],ls='--',label='Karar eşiği');plt.axvspan(q.loc[q.risk==1,'cycle'].min(),q.cycle.max(),alpha=.15,label='Gerçek risk dönemi');plt.xlabel('Çevrim');plt.ylabel('Model olasılık skoru');plt.legend();save('02_risk_zaman_serisi')
# 3: Precision-recall
plt.figure(figsize=(7,5))
for k,p in probs.items():
    if k=='Temel':continue
    pr,re,_=precision_recall_curve(test.risk,p);plt.plot(re,pr,label=k)
plt.axhline(test.risk.mean(),ls='--',label='Pozitif sınıf oranı');plt.xlabel('Recall');plt.ylabel('Precision');plt.legend();save('03_precision_recall')
# 4: Hata karşılaştırması
results.set_index('model')[['FP','FN']].plot.barh(figsize=(8,4));plt.xlabel('Çevrim sayısı');save('04_hata_profili')
# 5: İlk doğru alarmın arızaya kalan çevrim sayısı (yanlış erken alarmlar ayrı)
lead=plot[plot.alarm & (plot.risk==1)].groupby('motor').RUL.max().reindex(sorted(plot.loc[plot.risk==1,'motor'].unique()),fill_value=0)
false=plot[plot.alarm & (plot.risk==0)].groupby('motor').size().reindex(sorted(plot.motor.unique()),fill_value=0)
lead.to_csv('motor_alarm_suresi.csv');false.to_csv('motor_yanlis_alarm.csv')
plt.figure(figsize=(10,4)); lead.plot.bar(ax=plt.gca()); plt.axhline(lead.mean(),ls='--',label=f'Ortalama: {lead.mean():.2f}'); plt.legend();plt.xlabel('Test motoru');plt.ylabel('İlk doğru alarmda kalan çevrim (0 = yok)');save('05_erken_uyari')
# 6: Doğrulama eşik analizi
p=models[best].predict_proba(val[cols_by_model[best]])[:,1];ts=np.linspace(.05,.95,19)
plt.figure(figsize=(8,4));plt.plot(ts,[f1_score(val.risk,p>=t,zero_division=0) for t in ts],label='F1');plt.plot(ts,[recall_score(val.risk,p>=t,zero_division=0) for t in ts],label='Recall');plt.plot(ts,[precision_score(val.risk,p>=t,zero_division=0) for t in ts],label='Precision');plt.axvline(thresholds[best],ls='--');plt.xlabel('Eşik');plt.legend();save('06_esik_analizi')


r=results.set_index('model').loc[best];tp,tn,fp,fn=[int(r[k]) for k in ['TP','TN','FP','FN']]
for name,num,den in [('Accuracy',tp+tn,tp+tn+fp+fn),('Precision',tp,tp+fp),('Recall',tp,tp+fn),('Specificity',tn,tn+fp),('F1',2*tp,2*tp+fp+fn)]:
    print(f'{name}: {num}/{den} = {num/den if den else 0:.4f}')
print('İlk doğru alarm üreten motor sayısı:',(lead>0).sum(),'/',len(lead))
print('Risk dönemi dışında en az bir alarm üreten motor sayısı:',(false>0).sum(),'/',len(false))
with zipfile.ZipFile('YZL405_yeni_ciktilar.zip','w') as z:
    for f in ['yeni_sonuclar.csv','motor_alarm_suresi.csv','motor_yanlis_alarm.csv']+ [p.name for p in Path('.').glob('0[1-6]_*.png')]:z.write(f)
last=plot.groupby('motor').tail(1)
plot.to_csv('predictions.csv',index=False)
last.to_csv('last_cycle.csv',index=False)
print('Son çevrim matrisi:',confusion_matrix(last.risk,last.alarm,labels=[0,1]).tolist())
print('Seçilen model:',best,'ortalama ilk doğru alarm:',lead.mean())
from importlib.metadata import version
Path('requirements.txt').write_text('\n'.join(f'{k}=={version(k)}' for k in ['numpy','pandas','matplotlib','scikit-learn'])+'\n')