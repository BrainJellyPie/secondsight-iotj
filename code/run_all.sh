#!/bin/bash
# All experiments in their order. Finished parts are not repeated, so that the script can be started again after an interruption.
#
# usage: bash run_all.sh RAW WORK [stage ...]      stages: data main more extra llm collect (default: all of them, in this order)
# RAW: folder with the downloaded archives; WORK: folder for intermediate results; JOBS: number of parallel processes (default 2)
set -e
RAW=$(realpath "$1"); mkdir -p "$2"; WORK=$(realpath "$2"); shift 2
cd "$(dirname "$0")"
export NT=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 WORK PYTHONPATH="$PWD:$PWD/../figures"
JOBS=${JOBS:-2}
STAGES=${*:-data main more extra llm collect}
ALL="uci bdg_electricity bdg_chilledwater bdg_steam london swiss spain denmark"
THREE="uci london denmark"
mkdir -p "$WORK"/{pop,main,more,extra,log}

# reads lines "RESULT_FILE script arguments ..." and calls the scripts whose result file does not exist yet; messages go to WORK/log
work() {
  xargs -P "$JOBS" -L 1 bash -c '[ -e "$WORK/$0" ] || python "$@" > "$WORK/log/$(echo "$0" | tr / _).txt" 2>&1 || echo "error, see $WORK/log/$(echo "$0" | tr / _).txt"'
}

for stage in $STAGES; do
  echo "stage $stage"
  case $stage in
  data)
    for p in uci bdg london swiss spain denmark; do
      f=$p; [ $p = bdg ] && f=bdg_steam
      [ -e "$WORK/pop/$f.npz" ] || python prep.py "$RAW" "$WORK/pop" $p
    done ;;
  main)
    for s in 0 1 2; do for p in $ALL; do echo "main/main_${p}_$s.pkl run_main.py $WORK $WORK/main $p $s"; done; done | work ;;
  more)
    [ -e "$WORK/theory.npz" ] || python theory.py "$WORK/theory.npz"
    [ -e "$WORK/settings.json" ] || python settings.py "$WORK" "$WORK/settings.json"
    { for p in $ALL; do for part in ablate lookalike nolevel; do echo "more/${part}_$p.pkl run_more.py $WORK $WORK/more $part $p"; done; done
      for p in $THREE; do for part in length history dial; do echo "more/${part}_$p.pkl run_more.py $WORK $WORK/more $part $p"; done; done
      for p in london swiss denmark; do echo "more/library_$p.pkl run_more.py $WORK $WORK/more library $p"; done
      echo "more/transfer_all.pkl run_more.py $WORK $WORK/more transfer"; } | work
    python reread.py "$WORK" "$WORK/more"
    [ -e "$WORK/more/lineup.npy" ] || python figdata.py "$WORK" "$WORK/more/lineup.npy" swiss
    python thumbs.py "$WORK" "$WORK/more/method_thumbs.npz" ;;
  extra)
    X="$WORK $WORK/extra"
    { for s in 0 1 2; do for p in $ALL; do
        echo "extra/readers_${p}_$s.pkl readers.py $X $p $s"
        for part in strongest indep tariff; do echo "extra/${part}_${p}_$s.pkl further.py $X $part $p $s"; done
        for part in evidence full; do echo "extra/${part}_${p}_$s.pkl versions.py $X $part $p $s"; done
        for part in single tariff5; do echo "extra/${part}_${p}_$s.pkl selection_details.py $X $part $p $s"; done
        echo "extra/loss_${p}_$s.pkl dependence.py $X $p $s"
      done; done
      for p in $ALL; do
        echo "extra/fresh_${p}_0.pkl further.py $X fresh $p 0"
        echo "extra/strong_${p}_0.pkl versions.py $X strong $p 0"
        echo "extra/plain_${p}_0.pkl selection_details.py $X plain $p 0"
        echo "extra/defect/main_$p-defect_0.pkl defects.py $X $p"
        [ $p = london ] || echo "extra/seasons/main_${p}_0.pkl groups.py $X seasons $p all"
      done
      for p in $THREE; do
        echo "extra/cap_${p}_0.pkl further.py $X cap $p 0"
        echo "extra/capsave_${p}_0.pkl versions.py $X capsave $p 0"
        echo "extra/checks_$p.pkl caps_and_new_customers.py $X $p"
        for k in 1 2 3 5 7 10; do echo "extra/length${k}_${p}_0.pkl versions.py $X length$k $p 0"; done
        for v in 0 1 2 4 8 16; do echo "extra/panel_history_${p}_$v.pkl panels.py $X history $p $v"; done
      done
      for p in london swiss denmark; do for v in 25 50 100 200 400; do echo "extra/panel_library_${p}_$v.pkl panels.py $X library $p $v"; done; done
      for g in Education Office; do echo "extra/similar/main_bdg_electricity-${g}_0.pkl groups.py $X similar bdg_electricity $g"; done
      for p in london swiss spain denmark; do for g in 0 1 2; do echo "extra/similar/main_$p-${g}_0.pkl groups.py $X similar $p $g"; done; done
      for k in Rat Hog Fox Bull; do echo "extra/site/main_site-${k}_0.pkl versions.py $X site $k 0"; done
      for p in bdg_electricity bdg_chilledwater bdg_steam swiss spain denmark; do echo "extra/gaps/main_$p-past_0.pkl gap_check.py $X $p"; done; } | work ;;
  llm)
    python run_llm.py "$WORK" "$WORK/more" Qwen/Qwen3-1.7B q17 40 london swiss denmark
    python run_llm.py "$WORK" "$WORK/more" Qwen/Qwen3-4B q4 40 london swiss denmark ;;
  collect)
    F=../figures; O=../results; mkdir -p $O
    python collect.py "$WORK" $F/experiment_data.npy
    cp "$WORK/more/lineup.npy" $F/lineup.npy; cp "$WORK/more/method_thumbs.npz" $F/method_thumbs.npz
    python tables.py $F/experiment_data.npy $O/tables
    python example.py "$WORK" $F/lineup.npy $F/experiment_data.npy $O/tables/table_III.csv
    python stated_values.py "$WORK" $F/experiment_data.npy $O/stated_values.txt
    for f in fig1_method fig2_lineup fig3_compare fig4_claims fig5_conditions fig6_use figS1_traits; do python $F/$f.py; done ;;
  esac
done
