# 5-seed confirmation run (Kaggle CPU kernel): hapt motionsense seeds 0,1,2,3,4, purged split + predictions.
import glob, os, shutil, subprocess, sys
root = glob.glob('/kaggle/input/**/code', recursive=True)[0].rsplit('/code', 1)[0]
W = '/kaggle/working'
shutil.copytree(root + '/code', W + '/code', dirs_exist_ok=True)
print('input', root, 'cpus', os.cpu_count(), flush=True)
for ds in "hapt motionsense".split():
    subprocess.run([sys.executable, '-u', W + '/code/run_grid.py', root + '/processed', W + '/grid_confirm_hapt-ms.csv',
                    ds, '0,1,2,3,4', '--preds', W + '/preds'], check=True)
shutil.make_archive(W + '/preds_hapt-ms', 'zip', W + '/preds'); shutil.rmtree(W + '/preds'); shutil.rmtree(W + '/code')
print('DONE', flush=True)
