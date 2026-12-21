/*
 * New Reality | MagicBrain vote counter, integrated in native/votes.c.
 * GNU assembler, Intel syntax, Linux x86-64 System V, POPCNT required.
 *
 * int32_t nr_vote_surplus64(uint64_t x, uint64_t prototype_i,
 *     uint64_t known, uint64_t differing_ij, uint32_t threshold);
 *
 * Fixed binary prototypes, 1..64 coordinates. Bit 0 = first coordinate.
 * Unused high bits of known and differing_ij must be zero.
 * known = observed unambiguous bits, all eligible for correction.
 * differing_ij = prototype_i XOR prototype_j, masked to the domain.
 * threshold = floor(popcount(differing_ij)/2) + e, with 0 <= e <= 64.
 * Caller validates domains, CPU support and threshold before dispatch.
 * Signed return range [-96,32] for valid arguments. > 0 proves the strict
 * pairwise win for all hidden completions and at most e known
 * flips. <= 0 means unproven, not a certified loss. Check EVERY rival.
 * The wrapper uses e = 0 per word and adds back the local threshold.
 * Sum support and differing counts separately, then subtract the global
 * threshold once. Never sum the per-word surpluses.
 * This primitive does not classify out-of-bank objects or handle weights.
 */
.intel_syntax noprefix
.text
.globl nr_vote_surplus64
.type nr_vote_surplus64, @function
nr_vote_surplus64:
    xor     rdi, rsi       /* x XOR prototype_i */
    not     rdi            /* positions agreeing with i */
    and     rdi, rdx       /* retain known positions */
    and     rdi, rcx       /* only positions on which i and j differ */
    popcnt  rax, rdi       /* c_ij */
    sub     eax, r8d       /* c_ij - threshold */
    ret
.size nr_vote_surplus64, .-nr_vote_surplus64
.section .note.GNU-stack,"",@progbits
