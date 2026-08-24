#!/usr/bin/env bash
# THE THIRD AXIS — does the fusion VERDICT move with batch size?
#
# The merge axis asks which blocks join. The ops-per-kernel axis asks how big
# one fused kernel may get. Both hold the shape fixed and vary the plan. This
# script does the opposite: it holds the plan space alone and varies the
# SHAPE, asking whether the fuse-or-not answer itself flips as the tensors grow.
#
# WHY ANYONE WOULD EXPECT THAT. Korch (ASPLOS '24, arXiv:2406.09465, §6.4)
# reports it directly, on a Segformer subgraph where every operator is
# memory-intensive and fusable:
#
#   "fusing the entire graph is efficient with a batch size of 1 but suboptimal
#    with a batch size of 16, since TVM cannot generate a highly optimized
#    kernel for the entire graph"
#
# That is a mechanism none of this project's existing workloads touch. Register
# pressure, reduce-then-broadcast and layout cost are all properties of the
# graph. This one is a property of the COMPILER: codegen quality collapsing as
# kernel complexity grows, so the same partition that was right at a small
# shape stops being right at a large one. Korch's own figure captions say it
# picks the single-kernel strategy at batch 1 and the multi-kernel strategy at
# batch 16, where TVM always picks single.
#
# Transferability is a hypothesis, not a result. TVM's failure mode is about
# TVM's scheduling backend; Burn's CubeCL fuser is architecturally related and
# not identical. That is what this sweep exists to find out.
#
# WHAT A FLIP WOULD BE WORTH. A verdict that moves from FULL to NONE at some
# batch is a new member for the 4/4/4 matrix's thinnest column, bought with no
# new architecture at all — the same file, measured at a second shape. Both
# shapes get recorded, because "this architecture is full fusion" stops being
# true without its shape attached the moment one is found.
#
# WHY THE MLP ARM SWEEPS w1024 AND NOT w1025. Korch's mechanism is specifically
# "full fusion collapses at large shapes", so the arm has to START in the
# full-fusion category for a flip to mean anything. mlp@1024 is FULL (+5.83%);
# mlp@1025 is already NONE, and sweeping it tests nothing the hypothesis names.
#
#   BATCHES="256 512 1024" ARCH=mlp bash scripts/sweep-batch-size.sh
#
# Reads: ARCH, BATCHES, ROUNDS, SHAPE (the non-batch shape, env assignments),
#        and passes each batch through to the fusion-worth screen.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ARCH="${ARCH:-mlp}"
BATCHES="${BATCHES:-256 512 1024 2048}"
ROUNDS="${ROUNDS:-8}"
SHAPE="${SHAPE:-BLAZE_WIDTH=1024 BLAZE_DEPTH=8 BLAZE_EXPANSION=4}"

WORTH=scripts/measure-fusion-worth.sh
[ -f "$WORTH" ] || {
  echo "missing $WORTH — this script is a loop over that screen, not a" >&2
  echo "reimplementation of it. One owner for the protocol." >&2
  exit 1
}

echo "batch-size axis — arch=$ARCH  batches=[$BATCHES]  rounds=$ROUNDS"
echo "held fixed: $SHAPE"
echo
echo "A verdict is only a verdict where fusion worth clears its own band. Read"
echo "the SNR line on every row before reading any FULL/NONE label: a row whose"
echo "envelope sits inside the band is unclassifiable at that shape, and the"
echo "screen says so in those words."
echo

for b in $BATCHES; do
  echo "════════════════════════════════════════════════════════ batch=$b"
  # Each batch is a full alternated fusion-worth screen in its own right.
  # Deliberately NOT interleaved across batch values: different batches are
  # different workloads with different runtimes, so alternating them would
  # compare medians taken under different thermal loads without fixing
  # anything — the interleaving that matters is full-vs-none WITHIN a batch,
  # and the screen already does that.
  ROUNDS="$ROUNDS" ARCH="$ARCH" LABEL="$ARCH b$b" \
    SHAPE="$SHAPE BLAZE_BATCH=$b" \
    bash "$WORTH" 2>&1 | sed 's/^/  /'
  echo
done

echo "Done. A flip in the verdict column across batches is the result this"
echo "sweep exists to find; a null across the whole range is also a result and"
echo "is recorded as one, with the range that was actually covered."
