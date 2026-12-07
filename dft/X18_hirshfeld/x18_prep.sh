# usage: x18_prep.sh <src_dir> <name>   (run in ~/scratch/modular/dft/X18_hirshfeld; copies inputs, never touches the source)
src=$1; name=$2; mkdir -p $name
cp $src/POSCAR $name/POSCAR; cp $src/CHGCAR $name/CHGCAR
grep -v "ICHARG\|LVHAR\|LCHARG\|LORBIT\|NEDOS\|SYSTEM\|^#" $src/INCAR > $name/INCAR
cat >> $name/INCAR <<EOT
   SYSTEM  = X18_$name
   ICHARG  = 1
   LCHARG  = .FALSE.
   IVDW    = 20
EOT
echo "$src" > $name/SOURCE
