#include <cstdint>
#pragma once

using U64 = uint64_t;
using U32 = uint32_t;
using U16 = uint16_t;
using U8 = uint8_t;
using I32 = int32_t;
using I16 = int16_t;
using I8 = int8_t;
const U64 FileA = 0x0101010101010101;
const U64 FileB = FileA << 1;
const U64 FileC = FileA << 2;
const U64 FileD = FileA << 3;
const U64 FileE = FileA << 4;
const U64 FileF = FileA << 5;
const U64 FileG = FileA << 6;
const U64 FileH = FileA << 7;
const U64 Rank1 = 0xFF;
const U64 Rank2 = Rank1 << 8;
const U64 Rank3 = Rank1 << 16;
const U64 Rank4 = Rank1 << 24;
const U64 Rank5 = Rank1 << 32;
const U64 Rank6 = Rank1 << 40;
const U64 Rank7 = Rank1 << 48;
const U64 Rank8 = Rank1 << 56;
const U64 Files[8] = {FileA, FileB, FileC, FileD, FileE, FileF, FileG, FileH};
const U64 Ranks[8] = {Rank1, Rank2, Rank3, Rank4, Rank5, Rank6, Rank7, Rank8};
const int SCORE_INF = 29000;
const int SCORE_MATE = 28000;
const int SCORE_WIN = 27000;
const int SCORE_TB_WIN = 26000;
const int SCORE_MAX_EVAL = 20000;
const int MAX_TB_PIECES = 5;
const int SCORE_DRAW = 0;
const int EXPECTED_PV_NODE = 3;
const int EXPECTED_ALL_NODE = 2;
const int EXPECTED_CUT_NODE = 1;
constexpr int maxmaxdepth = 64;
constexpr int maxmoves = 128;
constexpr bool White = false;
constexpr bool Black = true;
enum PieceType : U8 {
  None = 0,
  Pawn = 2,
  Alfil = 3,
  Ferz = 4,
  Knight = 5,
  Rook = 6,
  King = 7
};
constexpr int defaultarenasize = 3145728;
// 2.9x the peak occupancy measured at 300 nodes/move (11211 nodes over a full
// datagen run). The arena is cleared once per root move, so this bounds a
// single search, and usage scales ~linearly with nodes/move: ~37 children per
// expansion here, so 32768 covers up to roughly 800. Overflow is no longer
// silent — generate_batched_selfplay_games counts dropped expansions and warns.
constexpr int datagenarenasize = 32768;
constexpr int datagenbatchsize = 284;
constexpr int datagenthreads = 8;
// Must match the batch dimension the search ONNX model was exported with.
constexpr int searchbatchsize = 32;
// Search-contempt node limit for datagen (0 = disabled).
// nscl=1 poisoned root_q with a +0.055..+0.107 optimism bias (worse corr with z
// than raw static_q) and degraded both run3 and run4 under Q_WEIGHT=48.
constexpr int contempt_nscl = 0;