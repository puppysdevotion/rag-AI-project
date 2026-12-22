from pathlib import Path
import datetime, sys, subprocess, os, zipfile
from verify import verify
os.chdir(Path(__file__).resolve().parent)
os.environ.update(PYTHONUTF8="1", HF_HOME=str(Path("hf").resolve()), HF_HUB_DOWNLOAD_TIMEOUT="180", HF_HUB_DISABLE_XET="1")
out=Path("runs")/datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
with (out/"raw.txt").open("w",encoding="utf8") as f:
    with subprocess.Popen([sys.executable,"-u","run_gpu.py","--ce",*sys.argv[1:]],stdout=subprocess.PIPE,encoding="utf8") as p:
        for line in p.stdout:
            f.write(line)
            if not line.startswith("DATA "): print(line,end="",flush=True)
        rc=p.wait()
verify(out)
with zipfile.ZipFile(out.with_suffix(".zip"),"w",8) as archive:
    for file in out.iterdir(): archive.write(file,file.name)
print(out.with_suffix(".zip"))
sys.exit(rc)
