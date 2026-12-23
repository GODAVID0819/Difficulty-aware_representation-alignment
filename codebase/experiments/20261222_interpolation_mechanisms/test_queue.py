"""Offline Slurm simulation: tests use no Slurm executable and never enqueue jobs."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parent


class Queue(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=d=Path(tmp.name)
        binaries=d/"bin"
        binaries.mkdir()
        # Deliberately do not inherit PATH. No fallthrough to a real Slurm executable.
        for program in ("flock","bash","awk","grep","cut","mkdir","mv","tee","date","dirname","cat"):
            (binaries/program).symlink_to(shutil.which(program))
        for program,script in {
            "squeue":'echo "$ACTIVE"',
            "sacct":'echo "$TERMINAL"',
            "sshare":'printf "acct|%s|1\\nmonitor|%s|1\\n" "$USER" "$USER"',
            "sbatch":'echo "$*" >> requests; n=$(<counter); n=$((n+1)); echo "$n" > counter; echo "$n;sim"',
            "scancel":'echo "$*" >> cancelled',
        }.items():
            program=binaries/program
            program.write_text("#!/bin/bash\n"+script+"\n")
            program.chmod(0o700)
        (d/"plan.json").write_text("{}")
        (d/"ledger.py").write_text('''from pathlib import Path
import sys
if sys.argv[1]=="resources":
    print("3 1 1 00:00:01 fixture")
elif not Path("done").exists():
    sys.exit(3)
''')
        (d/"summarize.py").write_text('from pathlib import Path\nPath("summary").touch()\n')
        shutil.copy(ROOT/"queue.sh",d/"queue.sh")
        (d/"spool").mkdir()
        shutil.copy(ROOT/"queue.sh",d/"spool/slurm_script")
        (d/"counter").write_text("1000\n")
        self.env=dict(os.environ,PATH=str(binaries),ACTIVE="",TERMINAL="TIMEOUT")

    def call(self,worker=None,ok=True,**kwargs):
        cmd=["/bin/bash","queue.sh","submit","acct","monitor"]
        if worker:
            kwargs["SLURM_JOB_ID"]=str(worker+1)
            cmd=["/bin/bash","spool/slurm_script","monitor","acct","monitor",str(worker),"fixture"]
        run=subprocess.run(cmd,cwd=self.folder,env=dict(self.env,**kwargs),capture_output=True,text=True)
        self.assertEqual(run.returncode==0,ok,run.stdout+run.stderr)
        return int((self.folder/"counter").read_text())

    def test_lifecycle(self):
        self.assertEqual(self.call(),1002)
        self.assertIn("--dependency=afterany:1001",(self.folder/"requests").read_text())
        self.assertEqual(self.call(ACTIVE="1001|interp-mechanisms\n1002|watch-interp-mech"),1002)
        self.assertEqual(self.call(1001),1004)
        self.assertIn("--dependency=afterany:1003",(self.folder/"requests").read_text())
        self.assertEqual(self.call(1001),1004)  # stale monitor
        self.assertEqual(self.call(1003,TERMINAL="RUNNING",ok=False),1004)
        self.assertEqual(self.call(1003,TERMINAL="OUT_OF_MEMORY",ok=False),1004)
        (self.folder/"done").touch()
        self.assertEqual(self.call(1003,TERMINAL="COMPLETED"),1004)
        self.assertTrue((self.folder/"summary").exists())
        self.assertEqual(len((self.folder/"jobs.tsv").read_text().splitlines()),2)


if __name__=="__main__":
    unittest.main()

