from protocol import *
from stable_bc import train

def model_path(model):
    return expert() if model=="rl" else RUN/"v2"/model/"best.ts"

def variants():
    for k,v in zip(("light","surface","friction"),(.62,.46,1.18)):
        write(CONFIG/f"holdout_{k}.json",scene(k,v))

if __name__=="__main__":
    for job in sys.argv[1:]:
        if job=="train":
            variants()
            for model in ["baseline","proprio","quarter","robust"]:
                train(model)
        elif job=="pilot":
            for model in ["robust","proprio","baseline","quarter"]:
                score(model_path(model),"pilot_"+model,50000,n=4)
        else:
            model,variant=job.split("/")
            params=None if variant=="base" else json.loads((CONFIG/f"holdout_{variant}.json").read_text())
            score(model_path(model),"v2_"+model+"_"+variant,70000,params)
