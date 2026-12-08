# -*- coding: utf-8 -*-
"""Home Credit Default Risk research experiments.

Stages:
  1. Baseline: LR, DT, RF, LightGBM, XGBoost.
  2. Literature-inspired imbalance methods x LightGBM/XGBoost:
     class weight, single RUS, multi-RUS, SMOTENC.
  3. Ablations for BOTH boosting models:
     Gain>0 feature selection, correlation filtering, RUS ratios,
     nested threshold selection, fixed-weight heterogeneous ensembles.
  4. Combination experiments (feature selection + imbalance method and
     heterogeneous ensembles). No automatic winner is declared.

External data augmentation is intentionally deferred. SMOTENC uses a stratified 40,000-row cap per outer training fold.
"""
from __future__ import annotations
import gc, json, re, time, warnings, logging, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
    precision_recall_curve, auc, log_loss, f1_score, matthews_corrcoef,
    confusion_matrix, precision_score, balanced_accuracy_score)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.utils import check_random_state
from scipy import sparse
from imblearn.over_sampling._smote.base import BaseSMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTENC, RandomOverSampler
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings('default')
SEED=42
N_SPLITS=5
DATA_DIR=Path('./dataset')
RESULT_DIR=Path('./research_results')
RESULT_DIR.mkdir(parents=True, exist_ok=True)
FULL_TRAIN=DATA_DIR/'home_credit_aggregated_train.parquet'
FULL_TEST=DATA_DIR/'home_credit_aggregated_test.parquet'
APP_TRAIN=DATA_DIR/'home_credit_application_only_train.parquet'
APP_TEST=DATA_DIR/'home_credit_application_only_test.parquet'
# Only the three conventional baselines use row caps for resource control.
LR_MAX_TRAIN_ROWS=60000
DT_MAX_TRAIN_ROWS=100000
RF_MAX_TRAIN_ROWS=100000
N_JOBS=4  # avoid oversubscribing CPU/RAM and reduce joblib memmap cleanup warnings
MULTIRUS_MODELS=5
SMOTENC_MAX_TRAIN_ROWS=40000  # stratified cap applied inside each outer training fold
SMOTENC_BATCH_SIZE=256  # chunk size for synthetic-row generation
SMOTENC_AUDIT_ROWS=[]
BMA_FEATURE_FRACTIONS=(0.25, 0.50, 0.75, 1.00)
BMA_WEIGHT_ROWS=[]

logging.basicConfig(
    filename=RESULT_DIR/'pipeline.log',
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    encoding='utf-8',
    force=True,
)

def progress(message):
    """Write progress immediately to terminal and persistent log."""
    stamp=time.strftime('%Y-%m-%d %H:%M:%S')
    line=f'[{stamp}] {message}'
    print(line, flush=True)
    logging.info(message)
    for handler in logging.getLogger().handlers:
        handler.flush()


def sanitize_names(columns):
    used={}; out=[]
    for c in columns:
        s=re.sub(r'[^A-Za-z0-9_]+','_',str(c)).strip('_') or 'feature'
        n=used.get(s,0); used[s]=n+1
        out.append(s if n==0 else f'{s}_{n}')
    return out


def read_data():
    if not FULL_TRAIN.exists() or not FULL_TEST.exists():
        raise FileNotFoundError('找不到 aggregated parquet，請先執行 build_features.py。')
    tr=pd.read_parquet(FULL_TRAIN); te=pd.read_parquet(FULL_TEST)
    if 'TARGET' not in tr or 'SK_ID_CURR' not in tr or 'SK_ID_CURR' not in te:
        raise KeyError('Train/test 缺少 TARGET 或 SK_ID_CURR')
    if tr.SK_ID_CURR.duplicated().any() or te.SK_ID_CURR.duplicated().any():
        raise ValueError('SK_ID_CURR 在 train/test 必須唯一')
    if tr.TARGET.isna().any() or not set(tr.TARGET.unique()).issubset({0,1}):
        raise ValueError('TARGET 必須是無缺失的 0/1')
    X=tr.drop(columns=['TARGET','SK_ID_CURR']).copy()
    Xt=te.drop(columns=['SK_ID_CURR']).copy()
    if list(X.columns)!=list(Xt.columns):
        raise ValueError('Train/test 原始特徵欄位不一致，請先檢查 build_features 輸出')
    return X,tr.TARGET.astype('int8').to_numpy(),Xt,te.SK_ID_CURR.to_numpy(),tr.SK_ID_CURR.to_numpy()


def read_application_only(expected_train_ids,expected_test_ids):
    """Load application-only data and verify row order against merged data."""
    if not APP_TRAIN.exists() or not APP_TEST.exists():
        raise FileNotFoundError('找不到 application-only parquet，請先執行 build_features.py。')
    tr=pd.read_parquet(APP_TRAIN)
    te=pd.read_parquet(APP_TEST)
    if 'TARGET' not in tr or 'SK_ID_CURR' not in tr or 'SK_ID_CURR' not in te:
        raise KeyError('Application-only train/test 缺少 TARGET 或 SK_ID_CURR')
    if not np.array_equal(tr.SK_ID_CURR.to_numpy(), expected_train_ids):
        raise ValueError('Application-only train 的 SK_ID_CURR 順序與 merged train 不一致')
    if not np.array_equal(te.SK_ID_CURR.to_numpy(), expected_test_ids):
        raise ValueError('Application-only test 的 SK_ID_CURR 順序與 merged test 不一致')
    if tr.SK_ID_CURR.duplicated().any() or te.SK_ID_CURR.duplicated().any():
        raise ValueError('Application-only train/test 的 SK_ID_CURR 必須唯一')
    if tr.TARGET.isna().any() or not set(tr.TARGET.unique()).issubset({0,1}):
        raise ValueError('Application-only TARGET 必須是無缺失的 0/1')
    X=tr.drop(columns=['TARGET','SK_ID_CURR']).copy()
    if list(X.columns)!=[c for c in te.columns if c!='SK_ID_CURR']:
        raise ValueError('Application-only train/test 特徵欄位不一致')
    return X,tr.TARGET.astype('int8').to_numpy()


def raw_filter(Xtr,Xva,max_missing=.85):
    # Fit missingness and constant filters on training fold only.
    keep=Xtr.columns[Xtr.isna().mean()<=max_missing].tolist()
    if not keep: raise ValueError('Missing-rate filter removed every feature')
    nunique=Xtr[keep].nunique(dropna=True)
    keep=nunique[nunique>1].index.tolist()
    if not keep: raise ValueError('Constant filter removed every feature')
    return Xtr[keep].copy(),Xva[keep].copy()


def encode_train_valid(Xtr,Xva):
    """Train-only category vocabulary; validation unknown categories become all-zero."""
    a=Xtr.copy().replace([np.inf,-np.inf],np.nan)
    b=Xva.copy().replace([np.inf,-np.inf],np.nan)
    cats=a.select_dtypes(include=['object','category','bool','string']).columns.tolist()
    nums=[c for c in a.columns if c not in cats]
    an=a[nums].apply(pd.to_numeric,errors='coerce').astype('float32')
    bn=b[nums].apply(pd.to_numeric,errors='coerce').astype('float32')
    if cats:
        da=pd.get_dummies(a[cats].astype('object'),dummy_na=True,dtype=np.uint8)
        db=pd.get_dummies(b[cats].astype('object'),dummy_na=True,dtype=np.uint8)
        db=db.reindex(columns=da.columns,fill_value=0)
        A=pd.concat([an.reset_index(drop=True),da.reset_index(drop=True)],axis=1)
        B=pd.concat([bn.reset_index(drop=True),db.reset_index(drop=True)],axis=1)
    else:
        A=an.reset_index(drop=True); B=bn.reset_index(drop=True)
    names=sanitize_names(A.columns)
    A.columns=names; B.columns=names
    # LightGBM/XGBoost accept NaN; no imputation is performed here.
    return A,B


def make_lgb(seed=SEED,**kw):
    p=dict(n_estimators=400,learning_rate=.05,num_leaves=31,max_bin=127,
           colsample_bytree=.8,subsample=.8,subsample_freq=1,reg_lambda=1.0,
           n_jobs=N_JOBS,random_state=seed,verbosity=-1)
    p.update(kw); return lgb.LGBMClassifier(**p)


def make_xgb(seed=SEED,**kw):
    p=dict(n_estimators=300,max_depth=5,learning_rate=.05,subsample=.8,
           colsample_bytree=.8,min_child_weight=5,reg_lambda=1.0,
           tree_method='hist',eval_metric='auc',n_jobs=N_JOBS,random_state=seed)
    p.update(kw); return xgb.XGBClassifier(**p)


def prior_correct(p,prior,train_prior):
    """Approximate prior-shift correction; not a probability calibration method."""
    p=np.clip(np.asarray(p,float),1e-7,1-1e-7)
    pi=np.clip(float(prior),1e-7,1-1e-7); pis=np.clip(float(train_prior),1e-7,1-1e-7)
    odds=p/(1-p)*(pi/(1-pi))/(pis/(1-pis))
    return odds/(1+odds)


def metrics(y,p,threshold=.5):
    p=np.clip(np.asarray(p,float),1e-7,1-1e-7)
    pr,rc,_=precision_recall_curve(y,p)
    pred=(p>=threshold).astype('int8')
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'ROC_AUC':roc_auc_score(y,p),'PR_AUC_trapezoid':auc(rc,pr),
      'Average_Precision':average_precision_score(y,p),'Log_Loss':log_loss(y,p,labels=[0,1]),
      'Threshold':threshold,'Precision':precision_score(y,pred,zero_division=0),
      'Sensitivity':tp/(tp+fn) if tp+fn else 0.,'Specificity':tn/(tn+fp) if tn+fp else 0.,
      'F1':f1_score(y,pred,zero_division=0),'MCC':matthews_corrcoef(y,pred),
      'Balanced_Accuracy':balanced_accuracy_score(y,pred),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}


def persist_experiment_checkpoint(label,oof,summary,fold_frame):
    """Persist each completed experiment so a later failure/restart loses less work."""
    out=RESULT_DIR/'experiment_checkpoints'
    out.mkdir(parents=True,exist_ok=True)
    slug=re.sub(r'[^A-Za-z0-9_-]+','_',str(label)).strip('_')[:150]
    np.save(out/f'{slug}_oof.npy',np.asarray(oof,dtype=np.float32))
    pd.DataFrame([summary]).to_csv(out/f'{slug}_summary.csv',index=False,encoding='utf-8-sig')
    fold_frame.to_csv(out/f'{slug}_fold_metrics.csv',index=False,encoding='utf-8-sig')


def stratified_sample_indices(y,cap,seed):
    if cap is None or len(y)<=cap: return np.arange(len(y))
    rng=np.random.RandomState(seed); cls,cnt=np.unique(y,return_counts=True)
    alloc=np.floor(cnt/cnt.sum()*cap).astype(int); alloc[-1]=cap-alloc[:-1].sum()
    out=[]
    for c,n in zip(cls,alloc):
        ix=np.flatnonzero(y==c); out.extend(rng.choice(ix,min(int(n),len(ix)),replace=False))
    return np.asarray(out,dtype=int)


def select_features(A,B,mode,model_name,y,seed):
    if mode=='all': return A,B
    if mode=='gain0':
        selector=make_lgb(seed,n_estimators=150) if model_name=='LightGBM' else make_xgb(seed,n_estimators=150)
        selector.fit(A,y)
        if model_name=='LightGBM': gain=selector.booster_.feature_importance(importance_type='gain')
        else: gain=selector.get_booster().get_score(importance_type='gain')
        if model_name=='XGBoost':
            vals=np.array([gain.get(col,0.) for col in A.columns])
        else: vals=np.asarray(gain)
        keep=np.flatnonzero(vals>0)
    elif mode=='corr098':
        # Correlation is calculated on the outer-training fold only.
        c=A.corr(method='pearson').abs()
        upper=c.where(np.triu(np.ones(c.shape,dtype=bool),k=1))
        drop=set(upper.columns[(upper>.98).any(axis=0)])
        keep=np.array([i for i,col in enumerate(A.columns) if col not in drop],dtype=int)
    else: raise ValueError(mode)
    if len(keep)==0: raise RuntimeError(f'{mode} removed all features')
    return A.iloc[:,keep],B.iloc[:,keep]


class ChunkedSMOTENC(SMOTENC):
    """SMOTENC with bounded-size synthetic-sample generation.

    It keeps the standard SMOTENC neighbor selection and categorical-mode
    rule, but generates synthetic rows in small batches. This avoids the
    multi-gigabyte temporary sparse addition seen in scipy's default
    all-at-once implementation. The input and output remain CSR sparse.
    """
    def __init__(self, categorical_features, *, generation_batch_size=256, **kwargs):
        self.generation_batch_size=generation_batch_size
        super().__init__(categorical_features=categorical_features, **kwargs)

    def _make_samples(self, X, y_dtype, y_type, nn_data, nn_num, n_samples,
                      step_size=1.0, y=None):
        sample_rng=check_random_state(self.random_state)
        sample_indices=sample_rng.randint(low=0, high=nn_num.size, size=n_samples)
        steps=step_size*sample_rng.uniform(size=n_samples)[:, np.newaxis]
        rows=np.floor_divide(sample_indices,nn_num.shape[1])
        cols=np.mod(sample_indices,nn_num.shape[1])

        # A separate, advancing stream handles ties in categorical neighbor
        # votes. The original estimator setting is restored after generation.
        original_random_state=self.random_state
        tie_rng=check_random_state(original_random_state)
        self.random_state=tie_rng
        chunks=[]
        try:
            for left in range(0,n_samples,self.generation_batch_size):
                right=min(left+self.generation_batch_size,n_samples)
                chunks.append(self._generate_samples(
                    X,nn_data,nn_num,rows[left:right],cols[left:right],
                    steps[left:right],y_type,y
                ))
        finally:
            self.random_state=original_random_state
        X_new=sparse.vstack(chunks,format='csr') if sparse.issparse(X) else np.vstack(chunks)
        y_new=np.full(n_samples,fill_value=y_type,dtype=y_dtype)
        return X_new,y_new

    def _generate_samples(self, X, nn_data, nn_num, rows, cols, steps,
                          y_type=None, y=None):
        rng=check_random_state(self.random_state)
        X_new=BaseSMOTE._generate_samples(self,X,nn_data,nn_num,rows,cols,steps,y_type,y)
        if sparse.issparse(X_new):
            X_new=X_new.tolil()
        neighbor_indices=nn_num[rows]
        n_cont=int(self.continuous_features_.size)
        category_sizes=[n_cont]+[cat.size for cat in self.categorical_encoder_.categories_]
        zero_median=math.isclose(float(self.median_std_[y_type]),0.0)
        for start_idx,end_idx in zip(np.cumsum(category_sizes)[:-1],np.cumsum(category_sizes)[1:]):
            width=int(end_idx-start_idx)
            flat_neighbors=neighbor_indices.reshape(-1)
            if zero_median:
                cat_start=int(start_idx-n_cont)
                block=self._X_categorical_minority_encoded[
                    flat_neighbors,cat_start:cat_start+width
                ]
            else:
                block=nn_data[flat_neighbors,start_idx:end_idx]
                if sparse.issparse(block):
                    block=block.toarray()
            block=np.asarray(block).reshape(len(rows),neighbor_indices.shape[1],width)
            votes=block.sum(axis=1)
            is_max=np.isclose(votes,votes.max(axis=1,keepdims=True))
            chosen=np.empty(len(rows),dtype=np.int32)
            for i in range(len(rows)):
                chosen[i]=rng.choice(np.flatnonzero(is_max[i]))
            if sparse.issparse(X_new):
                X_new[:,start_idx:end_idx]=0
                X_new[np.arange(len(rows)),start_idx+chosen]=1
            else:
                X_new[:,start_idx:end_idx]=0
                X_new[np.arange(len(rows)),start_idx+chosen]=1
        return X_new.tocsr() if sparse.issparse(X_new) else X_new


def smotenc_encode_and_resample(Xtr,ytr,Xva,seed,fold_label=''):
    """Stratified 40k-cap mixed-type SMOTENC, fitted only on outer-train.

    The cap is applied to the outer training fold BEFORE imputation, scaling,
    category encoding, and neighbor fitting. Validation remains complete.
    This is a resource-constrained SMOTENC experiment, not full-fold SMOTENC.
    """
    original_n=len(Xtr)
    sample_idx=stratified_sample_indices(ytr,SMOTENC_MAX_TRAIN_ROWS,seed)
    Xsm=Xtr.iloc[sample_idx].copy()
    ysm=np.asarray(ytr)[sample_idx]
    progress(f'SMOTENC {fold_label}: stratified sample {len(Xsm):,}/{original_n:,} outer-training rows; validation={len(Xva):,}')
    a=Xsm.copy().replace([np.inf,-np.inf],np.nan)
    b=Xva.copy().replace([np.inf,-np.inf],np.nan)
    cats=a.select_dtypes(include=['object','category','bool','string']).columns.tolist()
    # Original binary FLAG_* fields are categorical, even if pandas read them
    # as integers. Engineered aggregate count/ratio features remain numeric.
    for c in a.columns:
        if c.startswith('FLAG_') and c not in cats:
            vals=pd.to_numeric(a[c],errors='coerce').dropna().unique()
            if len(vals)>0 and set(vals.tolist()).issubset({0,1}):
                cats.append(c)
    nums=[c for c in a.columns if c not in cats]
    if not cats:
        raise ValueError('SMOTENC 找不到任何類別特徵；請檢查 build_features 輸出的 dtype/欄位定義。')
    if nums:
        imp=SimpleImputer(strategy='median')
        an=imp.fit_transform(a[nums].apply(pd.to_numeric,errors='coerce').astype('float32')).astype('float32',copy=False)
        bn=imp.transform(b[nums].apply(pd.to_numeric,errors='coerce').astype('float32')).astype('float32',copy=False)
        scaler=StandardScaler()
        an=scaler.fit_transform(an).astype('float32',copy=False)
        bn=scaler.transform(bn).astype('float32',copy=False)
    else:
        an=np.empty((len(a),0),np.float32)
        bn=np.empty((len(b),0),np.float32)

    if cats:
        enc=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1,dtype=np.float32)
        ac=enc.fit_transform(a[cats].astype('string').fillna('__MISSING__').astype(object))
        bc=enc.transform(b[cats].astype('string').fillna('__MISSING__').astype(object))
        matrix=sparse.hstack(
            [sparse.csr_matrix(an),sparse.csr_matrix(ac)],
            format='csr',dtype=np.float32
        )
        cat_idx=list(range(an.shape[1],an.shape[1]+len(cats)))
        sampler=ChunkedSMOTENC(
            categorical_features=cat_idx,random_state=seed,k_neighbors=5,
            sampling_strategy='auto',generation_batch_size=SMOTENC_BATCH_SIZE
        )
        n_pos=int(np.sum(ysm==1)); n_neg=int(np.sum(ysm==0))
        n_synthetic=max(0,max(n_pos,n_neg)-min(n_pos,n_neg))
        rough_peak=(SMOTENC_BATCH_SIZE*matrix.shape[1]*8)/(1024**3)
        progress(f'SMOTENC {fold_label}: fit_resample begins; sampled_rows={len(ysm):,}, numeric={len(nums):,}, categorical={len(cats):,}, synthetic_rows≈{n_synthetic:,}, batch_temp_estimate≈{rough_peak:.3f} GiB (rough estimate only)')
        res,yres=sampler.fit_resample(matrix,ysm)
        progress(f'SMOTENC {fold_label}: fit_resample complete; output={res.shape}, nnz={res.nnz:,}, dtype={res.dtype}')
        SMOTENC_AUDIT_ROWS.append({'Fold_Label':fold_label,'Outer_Train_Rows':original_n,'Sampled_Train_Rows':len(ysm),'Sampled_Negative':int((ysm==0).sum()),'Sampled_Positive':int((ysm==1).sum()),'Synthetic_Rows':int(len(yres)-len(ysm)),'Resampled_Rows':int(len(yres)),'Numeric_Features':len(nums),'Categorical_Features':len(cats),'Validation_Rows':len(Xva)})
        pd.DataFrame(SMOTENC_AUDIT_ROWS).to_csv(RESULT_DIR/'smotenc_sampling_audit_partial.csv',index=False,encoding='utf-8-sig')
        res_num=res[:,:len(nums)]
        res_cat_codes=res[:,len(nums):].toarray().astype(np.float32,copy=False)
        if res_cat_codes.shape[1] != len(cats):
            raise RuntimeError(f'SMOTENC categorical output shape mismatch: {res_cat_codes.shape[1]} != {len(cats)}')
        # OHE is fitted only on the sampled outer-training categories.
        ohe=OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float32)
        ohe.fit(ac)
        res_cat=ohe.transform(res_cat_codes)
        val_cat=ohe.transform(bc)
        A=sparse.hstack([res_num,res_cat],format='csr',dtype=np.float32)
        B=sparse.hstack([sparse.csr_matrix(bn),val_cat],format='csr',dtype=np.float32)
    else:
        raise RuntimeError('SMOTENC 類別欄位為空；已停止，避免把 SMOTE 誤標為 SMOTENC。')
    return A,np.asarray(yres),B


def fit_boosting(A,y,B,model_name,method,seed):
    prior=float(np.mean(y))
    if method=='class_weight':
        ratio=float((y==0).sum()/max(1,(y==1).sum()))
        model=make_lgb(seed,scale_pos_weight=ratio) if model_name=='LightGBM' else make_xgb(seed,scale_pos_weight=ratio)
        model.fit(A,y,**({'verbose':False} if model_name=='XGBoost' else {}))
        p=model.predict_proba(B)[:,1]
        effective=(ratio*prior)/(ratio*prior+(1-prior))
        return prior_correct(p,prior,effective)
    if method.startswith('rus_'):
        ratio=float(method.split('_')[1])
        sampler=RandomUnderSampler(sampling_strategy=ratio,random_state=seed)
        Ar,yr=sampler.fit_resample(A,y)
        model=make_lgb(seed) if model_name=='LightGBM' else make_xgb(seed)
        model.fit(Ar,yr,**({'verbose':False} if model_name=='XGBoost' else {}))
        return prior_correct(model.predict_proba(B)[:,1],prior,float(np.mean(yr)))
    if method=='ros_1.0':
        sampler=RandomOverSampler(sampling_strategy=1.0,random_state=seed)
        Ar,yr=sampler.fit_resample(A,y)
        model=make_lgb(seed) if model_name=='LightGBM' else make_xgb(seed)
        model.fit(Ar,yr,**({'verbose':False} if model_name=='XGBoost' else {}))
        return prior_correct(model.predict_proba(B)[:,1],prior,float(np.mean(yr)))
    if method=='multi_rus':
        preds=[]
        for m in range(MULTIRUS_MODELS):
            sampler=RandomUnderSampler(sampling_strategy=1.0,random_state=seed*100+m)
            Ar,yr=sampler.fit_resample(A,y)
            model=make_lgb(seed+m) if model_name=='LightGBM' else make_xgb(seed+m)
            model.fit(Ar,yr,**({'verbose':False} if model_name=='XGBoost' else {}))
            preds.append(prior_correct(model.predict_proba(B)[:,1],prior,float(np.mean(yr))))
        return np.mean(preds,axis=0)
    if method!='baseline': raise ValueError(method)
    model=make_lgb(seed) if model_name=='LightGBM' else make_xgb(seed)
    model.fit(A,y,**({'verbose':False} if model_name=='XGBoost' else {}))
    return model.predict_proba(B)[:,1]


def fit_bma_rus(A,y,B,model_name,seed):
    """BIC-inspired pseudo-model-averaging adaptation using inner holdout likelihood.

    Feature subsets are nested top-gain fractions (25/50/75/100%). Each
    candidate is trained with RUS 1:1 on an inner 80% split and scored on the
    untouched inner 20% at its natural class prevalence. Weights are
    proportional to exp(-0.5 * delta_score), where score = k*log(n_cal)-2*LL
    and k=number of selected features is only a complexity proxy. This is
    deliberately called an adaptation, NOT exact Bayesian model averaging or
    textbook BIC for boosted trees.
    """
    fit_idx,cal_idx=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
    Afit=A.iloc[fit_idx]; yfit=np.asarray(y)[fit_idx]
    Acal=A.iloc[cal_idx]; ycal=np.asarray(y)[cal_idx]
    selector=make_lgb(seed,n_estimators=150) if model_name=='LightGBM' else make_xgb(seed,n_estimators=150)
    selector.fit(Afit,yfit)
    if model_name=='LightGBM':
        gains=np.asarray(selector.booster_.feature_importance(importance_type='gain'),dtype=float)
    else:
        raw=selector.get_booster().get_score(importance_type='gain')
        gains=np.asarray([raw.get(col,0.0) for col in A.columns],dtype=float)
    order=np.argsort(-gains,kind='stable')
    order=order[gains[order]>0]
    if len(order)==0: order=np.arange(A.shape[1])
    prior=float(np.mean(yfit)); n_cal=len(ycal)
    candidate_rows=[]; candidate_columns=[]; used_sizes=set()
    for frac in BMA_FEATURE_FRACTIONS:
        size=max(1,int(np.ceil(len(order)*frac)))
        if size in used_sizes: continue
        used_sizes.add(size); cols=order[:size]
        As=Afit.iloc[:,cols]; Ac=Acal.iloc[:,cols]
        sampler=RandomUnderSampler(sampling_strategy=1.0,random_state=seed+len(candidate_rows))
        Ar,yr=sampler.fit_resample(As,yfit)
        model=make_lgb(seed+len(candidate_rows)) if model_name=='LightGBM' else make_xgb(seed+len(candidate_rows))
        model.fit(Ar,yr,**({'verbose':False} if model_name=='XGBoost' else {}))
        train_prior=float(np.mean(yr))
        p_cal=prior_correct(model.predict_proba(Ac)[:,1],prior,train_prior)
        p_cal=np.clip(p_cal,1e-7,1-1e-7)
        loglik=float(np.sum(ycal*np.log(p_cal)+(1-ycal)*np.log(1-p_cal)))
        k=int(len(cols))
        score=float(k*np.log(n_cal)-2.0*loglik)
        candidate_rows.append({'Model':model_name,'Seed':seed,'Feature_Fraction':frac,
            'N_Features':k,'N_Fit':len(yfit),'N_Calibration':n_cal,'Calibration_LogLikelihood':loglik,
            'BIC_Inspired_Score':score})
        candidate_columns.append(cols.copy())
    scores=np.asarray([r['BIC_Inspired_Score'] for r in candidate_rows],dtype=float)
    logw=-0.5*(scores-scores.min())
    weights=np.exp(logw-logw.max()); weights=weights/weights.sum()
    for row,w in zip(candidate_rows,weights):
        row['Pseudo_Posterior_Weight']=float(w)
        BMA_WEIGHT_ROWS.append(row)
    pd.DataFrame(BMA_WEIGHT_ROWS).to_csv(RESULT_DIR/'bma_candidate_weights_partial.csv',index=False,encoding='utf-8-sig')
    # Refit each weighted candidate on the complete outer-training fold before
    # generating outer-validation predictions; calibration labels never enter fit.
    candidate_predictions=[]
    for j,cols in enumerate(candidate_columns):
        As=A.iloc[:,cols]
        sampler=RandomUnderSampler(sampling_strategy=1.0,random_state=seed+1000+j)
        Ar,yr=sampler.fit_resample(As,y)
        model=make_lgb(seed+1000+j) if model_name=='LightGBM' else make_xgb(seed+1000+j)
        model.fit(Ar,yr,**({'verbose':False} if model_name=='XGBoost' else {}))
        candidate_predictions.append(prior_correct(model.predict_proba(B.iloc[:,cols])[:,1],float(np.mean(y)),float(np.mean(yr))))
    progress(f'BMA-RUS {model_name}: inner-holdout pseudo-weights '+', '.join(f"{r['Feature_Fraction']:.0%}={w:.3f}" for r,w in zip(candidate_rows,weights)))
    return np.average(np.vstack(candidate_predictions),axis=0,weights=weights),float(np.average([r['N_Features'] for r in candidate_rows],weights=weights))


def fit_strategy(Xtr,ytr,Xva,model_name,method='baseline',feature_mode='all',fold=1):
    seed=SEED+fold
    if method=='smotenc':
        Ar,yr,B=smotenc_encode_and_resample(Xtr,ytr,Xva,seed,fold_label=f'{model_name} fold {fold}')
        model=make_lgb(seed) if model_name=='LightGBM' else make_xgb(seed)
        progress(f'SMOTENC {model_name} fold {fold}: fitting downstream classifier on sparse matrix {Ar.shape}')
        model.fit(Ar,yr,**({'verbose':False} if model_name=='XGBoost' else {}))
        pred=prior_correct(model.predict_proba(B)[:,1],float(np.mean(ytr)),float(np.mean(yr)))
        return pred,Ar.shape[1]
    A,B=encode_train_valid(Xtr,Xva)
    A,B=select_features(A,B,feature_mode,model_name,ytr,seed)
    if method=='bma_rus':
        pred,nfeat=fit_bma_rus(A,ytr,B,model_name,seed)
        return pred,int(round(nfeat))
    p=fit_boosting(A,ytr,B,model_name,method,seed)
    return p,A.shape[1]


def run_cv(X,y,folds,model_name,method='baseline',feature_mode='all',category=''):
    label=f'{category} | {model_name} | {method} | {feature_mode}'
    progress(f'RUN {category}: {label}')
    oof=np.full(len(y),np.nan,dtype=np.float32); rows=[]
    for fold,(it,iv) in enumerate(folds,1):
        t=time.time()
        Xtr,Xva=raw_filter(X.iloc[it],X.iloc[iv]); ytr,yva=y[it],y[iv]
        progress(f'{label} fold {fold}/{len(folds)} started; train={len(ytr):,}, valid={len(yva):,}')
        p,nfeat=fit_strategy(Xtr,ytr,Xva,model_name,method,feature_mode,fold)
        oof[iv]=p
        row={'Experiment':label,'Category':category,'Model':model_name,'Method':method,
             'Feature_Mode':feature_mode,'Fold':fold,'N_Raw_Features':Xtr.shape[1],
             'N_Model_Features':nfeat,'Train_Rows':len(ytr),'Seconds':time.time()-t}
        row.update(metrics(yva,p,.5)); rows.append(row)
        progress(f"{label} fold {fold} complete: AUC={row['ROC_AUC']:.5f}, AP={row['Average_Precision']:.5f}, features={nfeat}, {row['Seconds']:.1f}s")
        gc.collect()
    if np.isnan(oof).any(): raise RuntimeError(f'OOF incomplete: {label}')
    f=pd.DataFrame(rows); s={'Experiment':label,'Category':category,'Model':model_name,'Method':method,'Feature_Mode':feature_mode,
       'N_Raw_Features_mean':f.N_Raw_Features.mean(),'N_Model_Features_mean':f.N_Model_Features.mean(),'Seconds_sum':f.Seconds.sum()}
    for m in ['ROC_AUC','PR_AUC_trapezoid','Average_Precision','Log_Loss','Precision','Sensitivity','Specificity','F1','MCC','Balanced_Accuracy']:
        s[m+'_mean']=f[m].mean(); s[m+'_std']=f[m].std(ddof=1)
    s['OOF_ROC_AUC']=roc_auc_score(y,oof); s['OOF_AP']=average_precision_score(y,oof); s['OOF_Log_Loss']=log_loss(y,np.clip(oof,1e-7,1-1e-7),labels=[0,1])
    persist_experiment_checkpoint(label,oof,s,f)
    return oof,s,f


def run_classic_cv(X,y,folds,name):
    oof=np.full(len(y),np.nan,np.float32); rows=[]
    for fold,(it,iv) in enumerate(folds,1):
        progress(f'{name} fold {fold}/{len(folds)} started')
        Xtr,Xva=raw_filter(X.iloc[it],X.iloc[iv]); A,B=encode_train_valid(Xtr,Xva)
        cap={'Logistic Regression':LR_MAX_TRAIN_ROWS,'Decision Tree':DT_MAX_TRAIN_ROWS,'Random Forest':RF_MAX_TRAIN_ROWS}[name]
        idx=stratified_sample_indices(y[it],cap,SEED+fold)
        imp=SimpleImputer(strategy='median')
        aa=imp.fit_transform(A.iloc[idx].to_numpy(dtype=np.float32)); bb=imp.transform(B.to_numpy(dtype=np.float32))
        if name=='Logistic Regression':
            sc=StandardScaler(); aa=sc.fit_transform(aa).astype(np.float32); bb=sc.transform(bb).astype(np.float32)
            model=LogisticRegression(max_iter=500,solver='lbfgs',n_jobs=N_JOBS)
        elif name=='Decision Tree': model=DecisionTreeClassifier(max_depth=8,min_samples_leaf=50,random_state=SEED+fold)
        else: model=RandomForestClassifier(n_estimators=200,max_depth=12,min_samples_leaf=20,n_jobs=N_JOBS,random_state=SEED+fold)
        model.fit(aa,y[it][idx]); p=model.predict_proba(bb)[:,1]; oof[iv]=p
        progress(f'{name} fold {fold} complete: train_rows={len(idx):,}, AUC={roc_auc_score(y[iv],p):.5f}')
        row={'Experiment':name,'Category':'Stage 1 - Baseline','Model':name,'Method':'baseline','Feature_Mode':'all','Fold':fold,
             'N_Raw_Features':Xtr.shape[1],'N_Model_Features':A.shape[1],'Train_Rows':len(idx)}; row.update(metrics(y[iv],p)); rows.append(row)
    f=pd.DataFrame(rows); s={'Experiment':name,'Category':'Stage 1 - Baseline','Model':name,'Method':'baseline','Feature_Mode':'all',
      'N_Raw_Features_mean':f.N_Raw_Features.mean(),'N_Model_Features_mean':f.N_Model_Features.mean()}
    for m in ['ROC_AUC','PR_AUC_trapezoid','Average_Precision','Log_Loss','Precision','Sensitivity','Specificity','F1','MCC','Balanced_Accuracy']:
        s[m+'_mean']=f[m].mean(); s[m+'_std']=f[m].std(ddof=1)
    s['OOF_ROC_AUC']=roc_auc_score(y,oof); s['OOF_AP']=average_precision_score(y,oof); s['OOF_Log_Loss']=log_loss(y,np.clip(oof,1e-7,1-1e-7),labels=[0,1])
    persist_experiment_checkpoint(name,oof,s,f)
    return oof,s,f


def best_f1_threshold(y,p):
    pr,rc,th=precision_recall_curve(y,p)
    if not len(th): return .5
    f1=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12)
    return float(th[int(np.nanargmax(f1))])


def threshold_cv(X,y,folds,model_name,method='baseline',feature_mode='all'):
    rows=[]; thresholds=[]
    for fold,(outer_train_idx,outer_valid_idx) in enumerate(folds,1):
        fit_idx,cal_idx=train_test_split(outer_train_idx,test_size=.2,stratify=y[outer_train_idx],random_state=SEED+fold)
        Xfit=X.iloc[fit_idx].copy()
        Xcal=X.iloc[cal_idx].copy()
        Xvalid=X.iloc[outer_valid_idx].copy()
        # Fit raw filters only on inner-fit data, then transform calibration and
        # outer validation using exactly the same retained raw columns.
        Xfit_f,Xcal_f=raw_filter(Xfit,Xcal)
        keep=Xfit_f.columns
        Xvalid_f=Xvalid[keep].copy()
        Xcombined=pd.concat([Xcal_f,Xvalid_f],ignore_index=True)
        pcombined,_=fit_strategy(Xfit_f,y[fit_idx],Xcombined,model_name,method,feature_mode,fold+100)
        pcal=pcombined[:len(cal_idx)]
        pvalid=pcombined[len(cal_idx):]
        threshold=best_f1_threshold(y[cal_idx],pcal)
        m05=metrics(y[outer_valid_idx],pvalid,.5); mt=metrics(y[outer_valid_idx],pvalid,threshold)
        rows.append({'Model':model_name,'Method':method,'Feature_Mode':feature_mode,'Fold':fold,
          'Fit_Rows':len(fit_idx),'Calibration_Rows':len(cal_idx),'Outer_Validation_Rows':len(outer_valid_idx),
          'Selected_Threshold':threshold,'ROC_AUC':mt['ROC_AUC'],'Average_Precision':mt['Average_Precision'],
          'F1_at_0.50':m05['F1'],'F1_at_selected':mt['F1'],'Sensitivity_at_0.50':m05['Sensitivity'],
          'Sensitivity_at_selected':mt['Sensitivity'],'Specificity_at_0.50':m05['Specificity'],
          'Specificity_at_selected':mt['Specificity'],'MCC_at_0.50':m05['MCC'],'MCC_at_selected':mt['MCC'],
          'Precision_at_selected':mt['Precision']})
        thresholds.append(threshold)
        progress(f'[THRESHOLD] {model_name}/{method}/{feature_mode} fold {fold}: t={threshold:.4f}')
    return pd.DataFrame(rows),thresholds


def ensemble_cv(y,folds,p1,p2,label,weight=.5):
    p=weight*p1+(1-weight)*p2; rows=[]
    for fold,(_,iv) in enumerate(folds,1): rows.append({'Experiment':label,'Category':'Stage 3/4 - Ensemble','Fold':fold,**metrics(y[iv],p[iv])})
    f=pd.DataFrame(rows); s={'Experiment':label,'Category':'Stage 3/4 - Ensemble','Model':'Ensemble','Method':'weighted_average','Feature_Mode':'varies'}
    for m in ['ROC_AUC','PR_AUC_trapezoid','Average_Precision','Log_Loss','Precision','Sensitivity','Specificity','F1','MCC','Balanced_Accuracy']:
        s[m+'_mean']=f[m].mean(); s[m+'_std']=f[m].std(ddof=1)
    s['OOF_ROC_AUC']=roc_auc_score(y,p); s['OOF_AP']=average_precision_score(y,p); s['OOF_Log_Loss']=log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])
    persist_experiment_checkpoint(label,p,s,f)
    return p,s,f


def main():
    BMA_WEIGHT_ROWS.clear(); SMOTENC_AUDIT_ROWS.clear()
    progress('Loading aggregated train/test data')
    X,y,Xtest,test_ids,train_ids=read_data(); folds=list(StratifiedKFold(n_splits=N_SPLITS,shuffle=True,random_state=SEED).split(X,y))
    appX,appy=read_application_only(train_ids,test_ids)
    if not np.array_equal(y,appy): raise ValueError('Application-only 與 merged train 的 TARGET 順序/內容不一致。')
    progress(f'Data loaded: train={len(y):,}, features={X.shape[1]:,}, positive_rate={np.mean(y):.5f}, folds={N_SPLITS}')
    summaries=[]; fold_frames=[]; oofs={}
    # Stage 1: conventional baselines.
    classic_oofs={}
    for name in ['Logistic Regression','Decision Tree','Random Forest']:
        p,s,f=run_classic_cv(X,y,folds,name); classic_oofs[name]=p; oofs[re.sub(r'\W+','_',name).lower()]=p; summaries.append(s); fold_frames.append(f)
    base={}
    for model in ['LightGBM','XGBoost']:
        p,s,f=run_cv(X,y,folds,model,'baseline','all','Stage 1 - Baseline')
        base[model]=p; oofs[f'baseline_{model.lower()}']=p; summaries.append(s); fold_frames.append(f)

    # Application-only vs multi-table comparison, same folds and same boosters.
    for model in ['LightGBM','XGBoost']:
        p,s,f=run_cv(appX,appy,folds,model,'baseline','all','Stage 3 - Application-only vs Multi-table')
        oofs[f'application_only_{model.lower()}']=p; summaries.append(s); fold_frames.append(f)

    # Stage 2: all requested imbalance strategies are tested on BOTH models.
    stage2={}
    strategies=['class_weight','rus_1.0','ros_1.0','multi_rus','smotenc','bma_rus']
    for model in ['LightGBM','XGBoost']:
        for method in strategies:
            p,s,f=run_cv(X,y,folds,model,method,'all','Stage 2 - Literature-inspired')
            stage2[(model,method)]=p; oofs[f'{model.lower()}_{method}']=p; summaries.append(s); fold_frames.append(f)

    # Stage 3A: feature selection for BOTH models.
    selected={}
    for model in ['LightGBM','XGBoost']:
        for mode in ['gain0','corr098']:
            p,s,f=run_cv(X,y,folds,model,'baseline',mode,'Stage 3 - Feature selection')
            selected[(model,mode)]=p; oofs[f'{model.lower()}_{mode}']=p; summaries.append(s); fold_frames.append(f)

    # Stage 3B: RUS ratios for BOTH models; 1.0 duplicates single-RUS but kept as named ratio series.
    rus_ratio={}
    for model in ['LightGBM','XGBoost']:
        # Ratio 1.00 is the Stage 2 single-RUS result; reuse it rather than
        # rerunning the identical experiment.
        rus_ratio[(model,'1.00')]=stage2[(model,'rus_1.0')]
        oofs[f'{model.lower()}_rus_ratio_1.00']=rus_ratio[(model,'1.00')]
        for ratio in ['0.25','0.50']:
            p,s,f=run_cv(X,y,folds,model,f'rus_{ratio}','all','Stage 3 - RUS ratio')
            rus_ratio[(model,ratio)]=p; oofs[f'{model.lower()}_rus_ratio_{ratio}']=p; summaries.append(s); fold_frames.append(f)

    # Stage 3C: nested threshold evaluation for each principal strategy on both models.
    threshold_frames=[]
    for model in ['LightGBM','XGBoost']:
        for method,mode in [('baseline','all'),('class_weight','all'),('rus_0.25','all'),('multi_rus','all'),('bma_rus','all'),('baseline','gain0')]:
            td,_=threshold_cv(X,y,folds,model,method,mode); threshold_frames.append(td)
            threshold_dir=RESULT_DIR/'experiment_checkpoints'; threshold_dir.mkdir(parents=True,exist_ok=True)
            td.to_csv(threshold_dir/f'threshold_{model}_{method}_{mode}.csv',index=False,encoding='utf-8-sig')
    pd.concat(threshold_frames,ignore_index=True).to_csv(RESULT_DIR/'stage3_threshold_nested_cv.csv',index=False,encoding='utf-8-sig')

    # Stage 3D: fixed 50:50 heterogeneous ensembles for the predeclared principal strategies.
    for method,pair in [('baseline',(base['LightGBM'],base['XGBoost'])),
                        ('multi_rus',(stage2[('LightGBM','multi_rus')],stage2[('XGBoost','multi_rus')])),
                        ('class_weight',(stage2[('LightGBM','class_weight')],stage2[('XGBoost','class_weight')])),
                        ('bma_rus',(stage2[('LightGBM','bma_rus')],stage2[('XGBoost','bma_rus')])),
                        ('gain0',(selected[('LightGBM','gain0')],selected[('XGBoost','gain0')]))]:
        p,s,f=ensemble_cv(y,folds,*pair,f'50:50 LGBM+XGB ({method})')
        oofs[f'ensemble_{method}']=p; summaries.append(s); fold_frames.append(f)

    # Stage 4: combinations; test feature selection + imbalance handling for BOTH models.
    combos={}
    for model in ['LightGBM','XGBoost']:
        for method in ['class_weight','rus_0.25','multi_rus','bma_rus']:
            p,s,f=run_cv(X,y,folds,model,method,'gain0','Stage 4 - Combination')
            combos[(model,method)]=p; oofs[f'combo_{model.lower()}_{method}']=p; summaries.append(s); fold_frames.append(f)
    for method in ['rus_0.25','multi_rus','class_weight','bma_rus']:
        p,s,f=ensemble_cv(y,folds,combos[('LightGBM',method)],combos[('XGBoost',method)],f'50:50 Gain>0 + {method} LGBM+XGB')
        oofs[f'ensemble_gain0_{method}']=p; summaries.append(s); fold_frames.append(f)

    # Stage 4 extra: compare several ensemble weights using OOF predictions.
    # Weights are predeclared, not optimized against the same validation labels.
    for w in [.25,.50,.75]:
        p,s,f=ensemble_cv(y,folds,base['LightGBM'],base['XGBoost'],f'Baseline ensemble LGBM weight={w:.2f}',w)
        oofs[f'ensemble_baseline_lgbm_weight_{w:.2f}']=p; summaries.append(s); fold_frames.append(f)

    summary=pd.DataFrame(summaries)
    summary.to_csv(RESULT_DIR/'all_experiment_summary.csv',index=False,encoding='utf-8-sig')
    app_compare=summary[(summary['Model'].isin(['LightGBM','XGBoost'])) &
        (summary['Category'].astype(str).str.contains('Stage 1 - Baseline|Application-only',regex=True,na=False))].copy()
    app_compare.to_csv(RESULT_DIR/'application_only_vs_multitable.csv',index=False,encoding='utf-8-sig')
    pd.concat(fold_frames,ignore_index=True,sort=False).to_csv(RESULT_DIR/'all_fold_metrics.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(RESULT_DIR/'all_oof_predictions.npz',y=y,**oofs)
    if BMA_WEIGHT_ROWS:
        pd.DataFrame(BMA_WEIGHT_ROWS).to_csv(RESULT_DIR/'bma_candidate_weights.csv',index=False,encoding='utf-8-sig')
    if SMOTENC_AUDIT_ROWS:
        pd.DataFrame(SMOTENC_AUDIT_ROWS).to_csv(RESULT_DIR/'smotenc_sampling_audit.csv',index=False,encoding='utf-8-sig')
    # A compact shortlist only; deliberately do NOT auto-select a final model.
    shortlist=summary[summary['Category'].astype(str).str.contains('Stage 4|Ensemble|Stage 1 - Baseline|Application-only',regex=True,na=False)].copy()
    shortlist.sort_values('ROC_AUC_mean',ascending=False).to_csv(RESULT_DIR/'stage4_candidate_comparison.csv',index=False,encoding='utf-8-sig')
    with open(RESULT_DIR/'experiment_manifest.json','w',encoding='utf-8') as f:
        json.dump({'seed':SEED,'n_splits':N_SPLITS,'external_data_augmentation':'deferred',
          'final_model_selection':'not automatic; review Stage 4 candidate comparison and fold-level metrics first',
          'smotenc_training_rows':f'stratified cap of {SMOTENC_MAX_TRAIN_ROWS} rows sampled only from each outer-training fold; outer validation remains complete; sparse CSR; chunked synthetic generation',
          'smotenc_batch_size':SMOTENC_BATCH_SIZE,
          'smotenc_categorical_detection':'object/category/bool columns plus binary FLAG_* columns; engineered aggregate count/ratio features remain numeric',
          'bma':'BIC-inspired pseudo-model averaging: inner 80/20 holdout likelihood with feature-count complexity proxy; an explicit adaptation, not textbook BIC or exact paper reproduction',
          'probability_prior_correction':'approximate label-shift correction for class weight and resampling; not calibration',
          'feature_selection':'fit only on each outer training fold','one_hot':'category vocabulary fit on training fold only'},f,ensure_ascii=False,indent=2)
    print('\nAll experiments finished. Results:',RESULT_DIR.resolve())
    progress('All experiments finished. Review stage4_candidate_comparison.csv; no final model is selected automatically.')

if __name__=='__main__':
    try:
        main()
    except Exception:
        logging.exception('Research pipeline terminated with an exception')
        raise
