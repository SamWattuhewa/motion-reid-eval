# SCIAMA job scripts (sanitised public copies)

The SLURM scripts used on the University of Portsmouth SCIAMA cluster. They ran with a fixed personal storage path;
in these copies it is `$SCIAMA_ROOT`, which must be set (for example `export SCIAMA_ROOT=/path/to/lustre/dir` before
`sbatch`, or `sbatch --export=ALL,SCIAMA_ROOT=...`). The report jobs' commit e-mail is generic. Nothing else differs
from the scripts that ran. The source manifest of the timing job is kept privately by the author.
