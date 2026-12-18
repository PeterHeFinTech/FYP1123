from diagnose import *
from sklearn.model_selection import train_test_split
from evaluation.fidelity.metrics.tstr import calculate_tstr,_configured_features
import copy
train,rest=train_test_split(real,test_size=.35,random_state=1130,stratify=real.action_taken)
val,test=train_test_split(rest,test_size=4/7,random_state=1130,stratify=rest.action_taken)
assert val.reset_index(drop=True).equals(read(base/'validation.csv'))
assert test.reset_index(drop=True).equals(read(base/'heldout.csv'))
features=_configured_features(schema)[0]
assert len(features)==91
print('Excluded:',set(real)-set(features),flush=True)
strict=copy.deepcopy(schema)
strict['tstr']['exclude_features']+=['interest_rate','rate_spread','hoepa_status','total_loan_costs','total_points_and_fees','origination_charges','discount_points','lender_credits','prepayment_penalty_term','intro_rate_period','aus-1','aus-2','aus-3','aus-4','aus-5','applicant_credit_score_type','co-applicant_credit_score_type']
if __name__=='__main__':
    path=sys.argv[1]
    for split in sys.argv[2:]:
        target=val if split=='validation' else test
        for mode,config in [('full',schema),('reduced',strict)]:
            results=[]
            for seed in [44,45,46]:
                d=read(f'{path}/s{seed}/synthetic.csv')
                assert set(d)==set(train) and len(d)==10000
                r=calculate_tstr(train.sample(10000,random_state=seed),d,target,config,42)
                assert (r.features_used==len(_configured_features(config)[0])).all()
                results.append(r.assign(seed=seed))
                print(mode,split,seed,r.auc.round(5).tolist(),flush=True)
            df=pd.concat(results)
            df.to_csv(f'{Path(path).name}_{split}_{mode}.csv',index=False)
            print(df.groupby(['model','source'])[['auc','balanced_accuracy','denied_recall','approved_recall']].mean().round(5).to_string(),flush=True)
