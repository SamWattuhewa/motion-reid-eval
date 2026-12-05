# 5-seed confirmation run (Kaggle CPU kernel): wisdm_watch seeds 0,, purged split + predictions.
import glob, os, shutil, subprocess, sys
root = glob.glob('/kaggle/input/**/code', recursive=True)[0].rsplit('/code', 1)[0]
W = '/kaggle/working'
shutil.copytree(root + '/code', W + '/code', dirs_exist_ok=True)
print('input', root, 'cpus', os.cpu_count(), flush=True)
for ds in "wisdm_watch".split():
    subprocess.run([sys.executable, '-u', W + '/code/run_grid.py', root + '/processed', W + '/grid_confirm_wisdm-s0.csv',
                    ds, '0,', '--preds', W + '/preds'], check=True)
shutil.make_archive(W + '/preds_wisdm-s0', 'zip', W + '/preds'); shutil.rmtree(W + '/preds'); shutil.rmtree(W + '/code')
print('DONE', flush=True)
