# B2: planar averages (x,y) of CHGCAR / LOCPOT along z + E_F, TOTEN, convergence (same awk as X4 x4bplanar.sh)
pa() { nice -n 19 awk -v T="$2" 'NR==3{a1=$1;a2=$2;a3=$3} NR==4{b1=$1;b2=$2;b3=$3} NR==5{c=sqrt($1^2+$2^2+$3^2); V=a1*(b2*$3-b3*$2)-a2*(b1*$3-b3*$1)+a3*(b1*$2-b2*$1)} NR==7{for(i=1;i<=NF;i++)nat+=$i}
  NR>8+nat && !g && NF==3 {nx=$1;ny=$2;nz=$3;g=1;n=0;next}
  g && n<nx*ny*nz {for(i=1;i<=NF;i++){k=int(n/(nx*ny)); s[k]+=$i; n++}; next}
  g && n>=nx*ny*nz {exit}
  END{printf "#%s c=%.4f nz=%d V=%.4f\n",T,c,nz,V; for(k=0;k<nz;k++) printf "%.6e\n", s[k]/(nx*ny)}' "$1" > "$3"; }
B=$HOME/scratch/modular/dft/B2_charged_layers
O=$B/planar; mkdir -p $O; rm -f $O/DONE
for d in $(cat $B/dirs.txt); do
  pa $B/$d/CHGCAR rho $O/$d.rho
  pa $B/$d/LOCPOT V $O/$d.V
  grep E-fermi $B/$d/OUTCAR | tail -1 > $O/$d.efermi
  grep "free  energy   TOTEN" $B/$d/OUTCAR | tail -1 > $O/$d.toten
  grep -c "aborting loop because EDIFF" $B/$d/OUTCAR > $O/$d.conv
done
# neutral references (X4, same geometries)
X=$HOME/scratch/modular/dft/X4_validation
for comp in LaFeAsO CaFeAsF; do for p in cation anion; do for D in 15 30; do
  d=$X/$comp/D+$D.00_$p; t=${comp}_${p}_D+$D.00_q+0.00
  [ -f $O/$t.V ] || pa $d/LOCPOT V $O/$t.V
  [ -f $O/$t.rho ] || pa $d/CHGCAR rho $O/$t.rho
  grep E-fermi $d/OUTCAR | tail -1 > $O/$t.efermi
  grep "free  energy   TOTEN" $d/OUTCAR | tail -1 > $O/$t.toten
done; done; done
echo ALLDONE > $O/DONE
