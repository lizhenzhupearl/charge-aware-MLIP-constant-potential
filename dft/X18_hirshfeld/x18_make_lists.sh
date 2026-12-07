# run in ~/scratch/modular/dft/X18_hirshfeld (login node: listing and tail only). Writes all.txt (src name est_seconds) and lists/L*.txt
cd ..; rm -f X18_hirshfeld/all.txt
add(){ f=$1; n=$2; fac=$3; t=$(tail -n 12 $f/OUTCAR | grep "Elapsed time" | awk '{print $4}'); echo "$f $n $(echo "$t $fac" | awk '{printf "%.0f", $1*$2}')" >> X18_hirshfeld/all.txt; }
for f in $(find X15_data -maxdepth 4 -name CHGCAR -size +1k | sed "s#/CHGCAR##" | sort); do add $f x15_$(echo $f | awk -F/ '{print $2"_"$3"_"$4}') 0.6; done
for f in $(find X2_physics_probe -maxdepth 3 -name CHGCAR -size +1k | sed "s#/CHGCAR##" | sort); do add $f x2_$(echo $f | awk -F/ '{print $2"_"$3}') 0.6; done
for f in $(find X4_validation -maxdepth 3 -name CHGCAR -size +1k | sed "s#/CHGCAR##" | sort); do add $f x4_$(echo $f | awk -F/ '{print $2"_"$3}') 0.6; done
for f in $(ls -d C2_AlPt/data/ref_* | sort); do [ -s $f/CHGCAR ] && add $f c2_$(basename $f) 0.3; done
cd X18_hirshfeld; mkdir -p lists; rm -f lists/L*.txt
sort -k3,3nr all.txt | awk -v cap=14400 'BEGIN{n=0} {best=-1; for(i=0;i<n;i++) if(load[i]+$3<=cap){best=i;break} if(best<0){best=n; n++} load[best]+=$3; printf "%s %s\n",$1,$2 >> sprintf("lists/L%02d.txt",best)} END{for(i=0;i<n;i++) printf "L%02d %.1f h\n", i, load[i]/3600}'
wc -l all.txt; awk '{s+=$3} END{printf "estimated total %.1f h\n", s/3600}' all.txt
