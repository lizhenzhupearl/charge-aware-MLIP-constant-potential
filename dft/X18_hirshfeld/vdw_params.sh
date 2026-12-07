# append rough Tkatchenko-Scheffler free-atom parameters (atomic units) in POSCAR species order; only needed because VASP has
# no defaults for La (and to be safe for all). They affect the dispersion energy only, which is not used; Hirshfeld charges do not depend on them.
declare -A A=( [La]=213.7 [Ca]=160.0 [O]=5.4 [F]=3.8 [Fe]=56.0 [As]=29.0 [Al]=60.0 [Pt]=42.4 )
declare -A C=( [La]=3884.5 [Ca]=2221.0 [O]=15.6 [F]=9.52 [Fe]=482.0 [As]=369.0 [Al]=528.0 [Pt]=347.1 )
declare -A R=( [La]=6.01 [Ca]=4.65 [O]=3.19 [F]=3.04 [Fe]=4.15 [As]=4.11 [Al]=4.33 [Pt]=4.00 )
d=$1; a=""; c=""; r=""
for el in $(sed -n 6p $d/POSCAR); do a="$a ${A[$el]}"; c="$c ${C[$el]}"; r="$r ${R[$el]}"; done
grep -v "VDW_" $d/INCAR > $d/INCAR.tmp && mv $d/INCAR.tmp $d/INCAR
printf "   VDW_ALPHA =%s\n   VDW_C6AU  =%s\n   VDW_R0AU  =%s\n" "$a" "$c" "$r" >> $d/INCAR
