# B2: planar averages (x,y) of CHGCAR / LOCPOT along z + E_F, TOTEN, convergence (same awk as X4 x4bplanar.sh)
pa() { nice -n 19 awk -v T="$2" 'NR==3{a1=$1;a2=$2;a3=$3} NR==4{b1=$1;b2=$2;b3=$3} NR==5{c=sqrt($1^2+$2^2+$3^2); V=a1*(b2*$3-b3*$2)-a2*(b1*$3-b3*$1)+a3*(b1*$2-b2*$1)} NR==7{for(i=1;i<=NF;i++)nat+=$i}
  NR>8+nat && !g && NF==3 {nx=$1;ny=$2;nz=$3;g=1;n=0;next}
  g && n<nx*ny*nz {for(i=1;i<=NF;i++){k=int(n/(nx*ny)); s[k]+=$i; n++}; next}
  g && n>=nx*ny*nz {exit}
  END{printf "#%s c=%.4f nz=%d V=%.4f\n",T,c,nz,V; for(k=0;k<nz;k++) printf "%.6e\n", s[k]/(nx*ny)}' "$1" > "$3"; }
B=$HOME/scratch/modular/dft/C2_AlPt
O=$B/planar_E0b; mkdir -p $O; rm -f $O/DONE_c
for d in $(cat $B/E0c_dirs.txt); do t=$(echo $d | tr / _)
  pa $B/$d/CHGCAR rho $O/$t.rho
  pa $B/$d/LOCPOT V $O/$t.V
  grep E-fermi $B/$d/OUTCAR | tail -1 > $O/$t.efermi
  grep "free  energy   TOTEN" $B/$d/OUTCAR | tail -1 > $O/$t.toten
  grep -c "aborting loop because EDIFF" $B/$d/OUTCAR > $O/$t.conv
done
echo ALLDONE > $O/DONE_c

