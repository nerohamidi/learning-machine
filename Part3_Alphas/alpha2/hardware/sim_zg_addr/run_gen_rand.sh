#!/bin/bash
# Randomized unit test of the RTL address generator (tb_gen_rand.v): W = 4, 8, 16, 3 seeds x 20000 passes each,
# plus mutants of the generator (copies in $TMPD, the RTL is not touched) that must FAIL.  Logs -> logs_rand/.
# Usage (env hdl):  ./run_gen_rand.sh [jobs=3]
cd "$(dirname "$0")"
J=${1:-3}
TMPD=${TMPDIR:-/tmp}/zg_gen_mut.$$
mkdir -p logs_rand $TMPD
for w in 4 8 16; do
  case $w in 4) P="-Ptb_gen_rand.GW=4 -Ptb_gen_rand.GLW=2 -Ptb_gen_rand.GCAP=16 -Ptb_gen_rand.GLC=4 -Ptb_gen_rand.GGB=9";;
             8) P="";;
            16) P="-Ptb_gen_rand.GW=16 -Ptb_gen_rand.GLW=4 -Ptb_gen_rand.GCAP=64 -Ptb_gen_rand.GLC=6 -Ptb_gen_rand.GGB=7";; esac
  iverilog -g2005 $P -o compiled_gen_rand_w$w -c filelist_gen_rand || exit 1
done
# mutants: (1) row-start count includes the issue's own offset+1, (2) one candidate too many skipped when
# the window has no hit, (3) the w-flag stream is ignored in OS, (4) padding columns not marked dead
mut() { sed "$2" rtl/$3 > $TMPD/m$1_$3; sed "s#rtl/$3#$TMPD/m$1_$3#" filelist_gen_rand > $TMPD/fl$1;
        iverilog -g2005 -o compiled_gen_rand_mut$1 -c $TMPD/fl$1 || exit 1; }
mut 1 's/popc(s_mk, s_i0 + 1.b1)/popc(s_mk, s_i0 + 2'"'"'d2)/' zg_addr_gen.v
mut 2 's/adv = !go ? 0 : hit ? i0 + 1.b1 : nv;/adv = !go ? 0 : hit ? i0 + 1'"'"'b1 : (nv != 0 ? nv + 1'"'"'b1 : nv);/' zg_addr_gen.v
mut 3 's/wire \[W-1:0\] live  = valid \& ~(dx | (osk ? dw : {W{1.b0}}));/wire [W-1:0] live  = valid \& ~dx;/' zg_addr_gen.v
mut 4 's/(pad_en \&\& !live_c)/1'"'"'b0/' zg_fbuf.v
for m in 1 2 3 4; do cmp -s rtl/zg_addr_gen.v $TMPD/m${m}_zg_addr_gen.v 2>/dev/null && { echo "mutant $m unchanged"; exit 1; }; done
cmp -s rtl/zg_fbuf.v $TMPD/m4_zg_fbuf.v && { echo "mutant 4 unchanged"; exit 1; }
{
  for w in 4 8 16; do for s in 1 2 3; do echo "w$w s$s compiled_gen_rand_w$w +n=20000 +seed=$s"; done; done
  for m in 1 2 3 4; do echo "mut$m s1 compiled_gen_rand_mut$m +n=2000 +seed=1"; done
} | xargs -P "$J" -L 1 bash -c 'vvp -n $3 "${@:4}" > logs_rand/$1_$2.log 2>&1; echo "$1 $2 $(grep -o "RESULT: [A-Z]*" logs_rand/$1_$2.log) $(grep -o "[0-9]* passes" logs_rand/$1_$2.log)"' _
rm -rf $TMPD
