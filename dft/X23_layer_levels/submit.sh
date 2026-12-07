#!/bin/bash
# X23: 4 jobs (submission throttle: keep queue small). Oracle runs first in X23_0.
cd "$(dirname "$0")"
qsub -N X23_0 -v DIRS="ORACLE_LaFeAsO_X4D15_anion Pb2F2_Ni2As2_anion_NM Y2O2_Ni2As2_anion_NM La2O2_Pd2As2_anion_NM Pb2F2_Pd2As2_anion_NM Bi2O2_Fe2As2_anion_NM" run_series.pbs
qsub -N X23_1 -v DIRS="Y2O2_Co2As2_anion_NM Bi2O2_Co2As2_anion_NM Bi2O2_Cr2As2_anion_NM Pb2F2_Cr2Si2_anion_NM Pb2F2_Fe2Bi2_anion_NM" run_series.pbs
qsub -N X23_2 -v DIRS="Y2O2_Co2As2_anion_FM Bi2O2_Cr2As2_anion_checker Pb2F2_Cr2Si2_anion_FM Pb2F2_Fe2Bi2_anion_FM" run_series.pbs
qsub -N X23_3 -v DIRS="Bi2O2_Co2As2_cation_NM Bi2O2_Cr2As2_cation_NM Bi2O2_Fe2As2_cation_NM Pb2F2_Ni2As2_cation_NM" run_series.pbs
