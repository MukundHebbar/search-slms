# Turing: our account and verified settings

Checked on the cluster on 2026-11-29. Where this disagrees with the wiki text below, this section is correct. The wiki text is kept unchanged after the divider.

## Account

| Item | Value |
|---|---|
| Login | `ssh mukund.hebbar@turing.iiit.ac.in` (needs IIIT LAN or VPN; key-based login works from the workstation) |
| Home | `/home/mukund.hebbar`, ZFS, 50 GB quota, **about 31 GB free** (check with `df -h ~`) |
| SLURM account | `priyesh.shukla` (pass `-A priyesh.shukla` every time) |
| QoS | `high` only (it is also the default). MaxWall 7 days. |
| Account-wide cap | `GrpTRES cpu=128, gres/gpu=8`, **shared by all ~30 users of `priyesh.shukla`**. If labmates hold GPUs, our jobs wait with reason `AssocGrpGRES`. |
| Account GPU budget | `GrpTRESMins gres/gpu=300000` (5,000 GPU-hours, account-wide) |

Our working budget is **8 GPUs, which is 2 four-GPU nodes**. It equals the whole account cap. Check `squeue -A priyesh.shukla` before submitting large jobs.

## Differences from the wiki text

- **Partition `u22` MaxTime is UNLIMITED**, not 4:00:00. The QoS wall time (7 days for `high`) applies.
- **Interactive jobs** (`srun`, `salloc`, `sinteractive`) **are capped at 6 hours.** Use `sbatch` for anything longer.
- **CPU-only jobs with more than 2 cores get 1 GPU added** by the submit filter for billing. Keep setup work (installs, downloads, CPU checks) at **`-c 2` with no `--gres`** and `--mem` of 15000M or less. **Never acquire GPUs for setup.** CUDA checks run inside sessions that already hold GPUs for real work.
- `sinteractive` defaults to account `research`, which is wrong for us. Its `-c N` sets **tasks** (`-n N`), not cpus-per-task.
- Module names carry the `u22/` prefix (for example `module load u22/cuda/12.4`). `cuda/12.6` does not exist. Available CUDA modules: 11.7, 11.8, 12.4, 12.9, 13.2.
- The login node runs **Rocky Linux 9.8**; compute nodes run **Ubuntu 22.04** (glibc 2.35, gcc 11.4, OpenJDK 11). **Build Python environments on a compute node.**
- **NVIDIA driver 570.211.01** (CUDA 12.8 driver API). CUDA 12.x user-space builds run through minor-version compatibility; CUDA 13 builds (`cu130`) do **not** run.
- Node features for `--constraint`: `l40s` (node05-09, node11-14), `rtx6000` (node01-04, RTX 6000 Ada 48 GB), `a100` (node10, 8x A100 40 GB). node15-19 belong to other accounts.
- Internet works on the login and compute nodes, at very different speeds by source:
  - **Hugging Face (parallel Xet) runs at 45–50 MiB/s** on compute nodes; a single stream gets about 13 MB/s.
  - **PyPI, PyTorch and GitHub package downloads to compute nodes run at about 3 MB/s in total.** A full vLLM environment takes about an hour to download, so build environments once in home and reuse them.
  - Stage each model once per node.

## Where things go

| Location | Shared? | Use for |
|---|---|---|
| `~/mas_slms/` (home) | All nodes, snapshotted | Code (rsync mirror of the laptop repo), the pinned upstream repo, **`uv` virtual environments**, small final results |
| `/scratch/$USER/mas_slms/` (on the compute node) | **That node only**, purged after about 15 days | Hugging Face cache (models, datasets), FAISS index, uv/vLLM/Triton caches, live run outputs and logs |
| `/scratch/nodeNN/$USER/` (on the login node) | Read-only view | Inspect or rsync results off a node after a job |

Never point `HF_HOME`, `UV_CACHE_DIR` or compile caches at home. Project paths are in `search/bcp/env.sh`.

## Commands with our account filled in

```bash
# From the laptop: push code, pull results (see search/bcp/sync.sh)
rsync -az --delete --exclude-from=search/bcp/rsync.exclude ./ mukund.hebbar@turing.iiit.ac.in:mas_slms/src/

# Interactive shell, 4 GPUs on one L40S node (6 h max)
salloc -A priyesh.shukla -p u22 --qos=high -N1 --gres=gpu:4 -c 32 --mem=200G -t 6:00:00 -C l40s
srun --pty bash -l          # inside the allocation
# Equivalent wrapper (note -c means tasks here): sinteractive -A priyesh.shukla -g 4 -c 32

# Batch job header
#SBATCH -A priyesh.shukla
#SBATCH -p u22
#SBATCH --qos=high
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -C l40s
#SBATCH -t 1-00:00:00

# Monitoring
squeue -A priyesh.shukla                 # whole account, to see the shared 8-GPU cap
sacct -j <jobid> -o JobID,State,Elapsed,AllocTRES%60,NodeList
sshare -A priyesh.shukla -a -l -o Account,User%20,GrpTRESRaw%200   # GPU-minutes used
```

---

# Official wiki text (unchanged)

== Overview == 
The Turing cluster comprises fourteen nodes, each equipped with either dual AMD EPYC 9124 processors or dual Intel Xeon Gold 6326 processors, offering 64 virtual cores per node. Each node provides 384 or 512 GB of high-speed memory (4800 MHz DDR5 ECC or 3200 MHz DDR4) and features four NVIDIA RTX 6000 or L40S GPUs. The nodes are interconnected via a 10 Gigabit Ethernet network and include 14 TB of local scratch storage. All compute nodes run Ubuntu 22.04 LTS, and job scheduling and resource management are handled by [https://slurm.schedmd.com/ SLURM]

== Getting Access to Turing ==

=== Purchasing GPU Hours and Access Requirements ===

Access to the Turing cluster is available through both paid and free-tier accounts.

Faculty members who require paid GPU resources can purchase the required GPU hours through the IMS portal by navigating to:

:<code>Projects → HPC Server Request → Add New</code>

The current usage rates are:

{| class="wikitable"
! Resource !! Rate
|-
| Medium QoS || ₹35 per GPU hour
|-
| High QoS || ₹45 per GPU hour
|-
| Additional Storage || ₹10 per GB per month
|}

A free-tier account with Low QoS is also available at no cost. Users who require free-tier access must obtain approval from their faculty advisor.

===Requesting a Turing account===

To request an account, please email [mailto:hpc.admin@iiit.ac.in hpc.admin@iiit.ac.in] from your institute email address, including the following information. Approval from the faculty advisor is mandatory.

*Name
*Roll Number / Employee ID
*Research Center / Group
*Faculty Advisor Name

If you do not have an institute email address - for example, in the case of interns - your faculty advisor must submit a request to the [mailto:help@iiit.ac.in IT Office] to create an LDAP entry. The request should indicate the duration of the required access and specify whether VPN access is needed.

===Logging in===

You can log in to Turing via SSH when on IIIT LAN. To access Turing from off-campus,  you must use [https://vpn.iiit.ac.in/ IIIT VPN].

Your user ID is your email address (with or without the domain name), and your password is the same as your email password.

<source lang="bash">
$ ssh -X email_id@turing.iiit.ac.in
</source>

===Changing Password===

You can change your password by visiting the [https://passwordreset.iiit.ac.in/ Password Reset Portal]. If you do not remember your current password, please contact the [mailto:help@iiit.ac.in IT Office] for assistance.

===Moving files to and from Turing===

To move a directory from local machine to Turing:
<source lang="bash">
$ scp -r local_directory email_id@turing.iiit.ac.in:
(or)
$ rsync -avz local_directory email_id@turing.iiit.ac.in:
</source>

To move a directory from Turing to local machine:
<source lang="bash">
$ scp -r email_id@turing.iiit.ac.in:remote_directory .
(or)
$ rsync -avz email_id@turing.iiit.ac.in:remote_directory .
</source>

Both '''scp''' and '''rsync'''  can transfer files locally or over a network. If a transfer is interrupted, '''rsync''' can resume from where it left off when the command is run again.

==  Compute Node Hardware, Partitions, Accounts, and QoS==

===Nodes===

{|class="wikitable"
|-
|Node
|CPU
|RAM
|GPU
|-
| Turing / Master
|2 x Intel Xeon Platinum 8360Y 2.40 GHz
|16 x 32 GB DDR4 3200 MHz
|None
|-
| node01
|2 x AMD EPYC 9124 3.0 GHz
|12 x 32 GB DDR4 4800 MHz
|4 x RTX 6000 48 GB
|-
| node02
|2 x AMD EPYC 9124 3.0 GHz
|12 x 32 GB DDR4 4800 MHz
|4 x RTX 6000 48 GB
|-
| node03
|2 x AMD EPYC 9124 3.0 GHz
|12 x 32 GB DDR4 4800 MHz
|4 x RTX 6000 48 GB
|-
| node04
|2 x AMD EPYC 9124 3.0 GHz
|12 x 32 GB DDR4 4800 MHz
|4 x RTX 6000 48 GB
|-
| node05
|2 x AMD EPYC 9124 3.0 GHz
|12 x 32 GB DDR4 4800 MHz
|4 x L40S 48 GB
|-
|node06
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|node07
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|node08
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|node09
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|node10
|2 x AMD EPYC 7742 2.25 GHz
|16 x 64 GB DDR4 3200 MHz
|8 x A100 40 GB
|-
|node11
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|node12
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|node13
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|node14
|2 x Intel Xeon 6326 2.9 GHz
| 16 x 32 GB DDR4 3200 MHz
|4 x L40S 48 GB
|-
|}

===Partitions===
{|class="wikitable"
|-
|Partition
|Nodes
|DefMemPerCPU
|MaxMemPerCPU
|Gres
|Maxtime
|-
|u22
|nodes[01-09,11-14]
|2048 MB
|8000 MB
|gpu:4
|4:00:00
|-
|u22
|node10
|2048 MB
|8000 MB
|gpu:8
|4:00:00
|}

===Accounts===
A SLURM account functions like a bank account for computing resources. Every user belongs to at least one account, and the resources consumed by a job are charged to the account specified at submission time. Each user is assigned to a SLURM account named after their faculty advisor's email ID (without the domain name).

===QoS===
{|class="wikitable"
|-
|QoS
|GrpTRES
|GrpTRESMins
|Maxwall
|Priority
|-
|low
|cpu=16, gres/gpu=1
|cpu=691200, gres/gpu=43200
|06:00:00
| 10
|-
|medium
|cpu=64, gres/gpu=4
|Account Limits
|4-00:00:00
|100
|-
|high
| cpu=128, gres/gpu=8
| Account Limits 
|7-00:00:00
|200
|-
|}

== Storage Overview ==

The cluster currently provides two storage locations for user data: /home and /scratch.

===/home===

The /home directory, located at /home/$USER, and mounted on all compute nodes, resides on ZFS-based storage with a disk quota of 50 GB disk. This space is intended for storing source code, scripts, essential data, and for installing Python packages.

Automated hourly and daily snapshots of user data are maintained and can be accessed at $HOME/.zfs/snapshot. The system retains 24 hourly and 7 daily snapshots. Sufficient storage space is allocated for snapshots (this does not count toward the home disk quota). However, significant data changes between snapshots (such as frequent deletion of old data and creation of new data) can consume the buffer space. You can check the space used by snapshots using the following command.
<source lang="bash">
﻿﻿﻿zfs list -t snapshot home/$USER
</source>
If a user encounters a "quota exceeded" error despite reported usage being below 50 GB, they should contact the system administrators at [mailto:hpc.admin@iiit.ac.in hpc.admin@iiit.ac.in]for assistance. Disk usage details can be checked using the '''ncdu''' command.

===/scratch===

Each compute node is equipped with 14 TB of NVMe-based scratch storage, where data is retained for up to 15 days. File deletion is governed by the last modification time. In cases where the scratch file system reaches capacity, files not associated with active jobs may be removed, even if they are less than 15 days old. Users are strongly encouraged to delete data from the scratch space upon job completion to maintain optimal performance and availability. The scratch directories of the compute nodes are accessible on the master node as read-only file systems and are mounted under /scratch/node01, /scratch/node02, and so forth. This space is intended for temporary or intermediate data generated during computation and should not be used for long-term storage.

===/pfs===

A parallel file system (PFS) will be made available in the future. This storage will provide high-performance, scalable access for data-intensive workloads and serve as a shared workspace across compute nodes.

==Policies==

===Account Policies===

===Software Policies===

===Security Policies===

===Backup Policies===

==Environment Modules ==
<source>
dot
module-git
module-info
modules
null
u22/amber/24
u22/cmake/3.31.7
u22/cmake/4.0.1
u22/cuda/9.2
u22/cuda/11.7
u22/cuda/11.8
u22/cuda/12.4
u22/cuda/12.9
u22/cudnn/9.1.0-cuda-12
u22/cudnn/9.7.0-cuda-12.8
u22/ffmpeg/7.1.1
u22/fftw/3.3.10
u22/gflags/2.2.2
u22/go/1.23.5
u22/google-glog/0.7.1
u22/gromacs/2021.4-plumed2
u22/gromacs/2023-plumed
u22/gromacs/2023-plumed-v2
u22/gromacs/2023.1-plumed
u22/gromacs/2024.3-plumed
u22/gromacs/2025.1
u22/intel/compiler-intel-llvm/2025.1.1
u22/intel/compiler-rt/2025.1.1
u22/intel/compiler/2025.1.1
u22/intel/mkl/2025.1
u22/intel/tbb/2022.1
u22/intel/umf/0.10.0
u22/lammps/29AUG24
u22/leptonica/1.85.0
u22/matlab/R2024a
u22/namd/3.0.1-multicore-cuda
u22/nvhpc/25.3
u22/openmpi/4.0.1-cuda-9.2
u22/openmpi/5.0.6
u22/openmpi/5.0.6-cuda
u22/openmpi/5.0.7-cuda-12.4
u22/plumed/2.8.0
u22/plumed/2.9.0
u22/plumed/2.9.1
u22/plumed/2.9.3
u22/python/3.12.4
u22/quantum.espresso/7.4.1
u22/quantum.espresso/7.4.1-v2
u22/quantum.espresso/7.4.1-v3
u22/R/4.1.3
u22/R/4.5.0
u22/RASPA2/2.0.47
u22/rclone/1.69.1
u22/singularity-ce/4.2.2
u22/TensorRT/10.8.0.43
u22/tesseract/5.5.0
u22/use.own
u22/vasp/6.4.2
use.own

</source>

==Job Submission==
Interactive jobs give you a shell on a compute node inside a Slurm allocation.

<syntaxhighlight lang="bash"> # Request: 12 CPU cores, partition u22, account xxx, 1 GPU sinteractive -c 12 -p u22 -A xxx -g 1
Example output:
salloc: Granted job allocation 141
user1@node03:~$
</syntaxhighlight>

Once allocated, you are on the compute node (e.g., node03) and can run commands normally:
<syntaxhighlight lang="bash">$ module load cuda/12.6
$ nvidia-smi 
$ python your_script.py </syntaxhighlight>

=== Notes ===
Your assigned GPU IDs are exposed via the environment variable:
    <syntaxhighlight lang="bash">

echo $CUDA_VISIBLE_DEVICES
</syntaxhighlight>
This value lists the GPU index/indices that your job is allowed to see.

=== Useful Slurm commands (interactive or batch) ===
<syntaxhighlight lang="bash">
$ squeue -u $USER # view your jobs
$ scontrol show job <jobid> # detailed job info
$ scancel <jobid> # cancel a job
</syntaxhighlight>

== Batch jobs ==

Batch jobs run non-interactively from a job script submitted with sbatch.

=== Submitting a batch job ===
<syntaxhighlight lang="bash">
sbatch jobscript.sh
</syntaxhighlight>

Outputs and errors typically go to files such as slurm-<jobid>.out unless overridden with #SBATCH --output=... and #SBATCH --error=....

== Sample batch script (Python) ==
<syntaxhighlight lang="bash"> 
#!/bin/bash 
#SBATCH -A xxx 
#SBATCH --qos=medium 
#SBATCH -n 12 
#SBATCH --gres=gpu:1 
#SBATCH --mem-per-cpu=2048 
#SBATCH --time=1-00:00:00 
#SBATCH --mail-type=END 

module load cuda/12.9

echo "Running on host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

python your_script.py
</syntaxhighlight>



==SLURM Commands for Account Coordinators==
A SLURM coordinator is a designated user responsible for managing access and resource utilization within specific SLURM accounts. Coordinators are granted permissions to manage users and compute resources associated with their assigned accounts.

Their primary responsibilities include:

* Adding or removing users from SLURM accounts
* Allocating CPU and GPU minutes
* Setting maximum CPU and GPU limits for users
* Cancelling or holding jobs
* Monitoring and reporting overall resource usage

The following sections outline the specific commands available to SLURM coordinators for performing these tasks.

===Add / Remove Users from a SLURM Account===
<pre>

$ sacctmgr add user <user_name> account=<account_name>
$ sacctmgr remove user <user_name> account=<account_name>
</pre>

===List Users Associated with a SLURM Account===
<pre>
$ sacctmgr list assoc account=<account_name> format=Account,User%20,GrpTRES%20,GrpTRESMins%30,QOS
</pre>

===Modify User Limits===
*Set a CPUMinutes quota of 6000 minutes and GPUMinutes quota of 600 minutes for a user
<pre>
$ sacctmgr modify user where user=<user_name> account=<account_name> set GrpTRESMins=cpu=6000 GrpTRESMins=gres/gpu=600
</pre>

* Set the maximum number of jobs a user can run to 1
<pre>
$ sacctmgr modify user where account=<account_name> name=<user_name> set MaxJobs=1
</pre>
* Set concurrent usage limit of 16 CPU cores and 1 GPU for a user
<pre>
$ sacctmgr modify user <user_name> set MaxTRES=cpu=16 MaxTRES=gres/gpu=1
</pre>

===List Jobs===
* by user
<pre>
$ squeue -u <user_name>
</pre>
* by account
<pre>
$ squeue -A <account_name>
</pre>

===Cancel Jobs===
* by job id
<pre>
$ scancel <jobid>
</pre>
* by user id
<pre>
$ scancel -u <user_name>
</pre>
* all jobs 
<pre>
$ scancel -A <account_name>
</pre>

===List Accumulated TRES-minutes for an Account===
<pre>
$ sshare -a -l -A <account_name> -n -o Account,User%20,GrpTRESRaw%110
</pre>

===Generate a Monthly Usage Report===
* Generate a usage report for October 25
<pre>
$ sreport cluster AccountUtilizationByUser Account=<account_name> -T cpu,gres/gpu  Start=10/01/25 End=11/01/25
</pre>
