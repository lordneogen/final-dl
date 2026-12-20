# Manage experiment IDs and Docker lifecycle without mixing run artifacts.
from __future__ import annotations
import argparse
import os
import subprocess
import uuid
from datetime import datetime
from scripts.env_config import load_env, env_int
from src.experiment_context import PROJECT_ROOT, validate_id, run_root, create_experiment, list_experiments, read_metadata, update_metadata

def compose(*args, env=None, check=True):
    return subprocess.run(["docker","compose","--profile","demo","--profile","smoke",*args],cwd=PROJECT_ROOT,env=env,check=check)

# Request a clean stop from the experiment, smoke-test and demo services.
def stop():
    compose("stop","-t","120","experiments","smoke","demo")

def generate_id():
    return datetime.now().strftime("exp-%Y%m%d-%H%M%S-")+uuid.uuid4().hex[:6]

# Select the experiment directory and pass its ID to the Compose service.
def launch(eid, *, demo=False, build=False):
    load_env()
    root=run_root(eid)
    if eid!="legacy" and not (root/"experiment.json").exists():
        raise ValueError(f"Experiment {eid} not found")
    settings=read_metadata(root)
    env={**os.environ,"DL_EXPERIMENT_ID":eid,"DL_BATCH_SIZE":str(settings.get("batch_size",env_int("DL_BATCH_SIZE",32))),
         "DL_CPU_WORKERS":str(settings.get("cpu_workers",env_int("DL_CPU_WORKERS",3)))}
    stop()
    compose("up","-d","metrics","prometheus","grafana",env=env)
    cmd=["up","-d","--no-deps","--force-recreate"]
    if build: cmd.append("--build")
    service = "demo" if demo else ("smoke" if settings.get("smoke") else "experiments")
    cmd.append(service)
    compose(*cmd,env=env)
    print(f"Selected experiment: {eid}\nFolder: {root}\n"
          + (f"Demo: http://localhost:{env_int('DEMO_PORT',8080)}" if demo else f"Logs: docker compose logs -f {service}"))

def main(argv=None):
    load_env()
    parser=argparse.ArgumentParser(description="Start, pause or resume independent experiments")
    choices=parser.add_subparsers(dest="command",required=True)
    new=choices.add_parser("new");new.add_argument("--id");new.add_argument("--batch-size",type=int,default=env_int("DL_BATCH_SIZE",32));new.add_argument("--cpu-workers",type=int,default=env_int("DL_CPU_WORKERS",3));new.add_argument("--build",action="store_true")
    for name in ("resume","demo"):
        sub=choices.add_parser(name);sub.add_argument("id");sub.add_argument("--build",action="store_true")
    choices.add_parser("list");choices.add_parser("stop");choices.add_parser("menu")
    args=parser.parse_args(argv)
    if args.command=="list":
        for row in list_experiments():
            print(f"{row['id']:<30} {row.get('status','legacy'):<12} {row.get('updated_at','')}")
        return 0
    if args.command=="stop":
        stop()
        return 0
    if args.command=="menu":
        print("1. New experiment\n2. Resume experiment\n3. Pause\n4. List\n5. Open demo")
        option=input("Select: ").strip()
        if option=="1":
            eid=input("Experiment ID (blank = automatic): ").strip()
            return main(["new", *(["--id",eid] if eid else [])])
        if option in ("2","5"):
            main(["list"])
            return main(["resume" if option=="2" else "demo",input("Experiment ID: ").strip()])
        return main(["stop" if option=="3" else "list"])
    if args.command=="new":
        eid=validate_id(args.id or generate_id())
        if args.batch_size<1 or args.cpu_workers<1:
            raise ValueError("Batch size and CPU workers must be positive")
        create_experiment(eid,batch_size=args.batch_size,cpu_workers=args.cpu_workers)
        launch(eid,build=args.build)
    else:
        launch(validate_id(args.id),demo=args.command=="demo",build=args.build)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
