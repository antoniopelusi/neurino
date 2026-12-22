#include "random.h"

static unsigned long long rng_state = 42;

/*
 * Sets the generator state: the same seed always gives the same sequence of numbers.
 */
void set_rng_seed(unsigned long long seed) {
    rng_state = seed;
}

/*
 * Returns a pseudo-random number in [0, 1).
 *
 * Linear congruential generator: state = a * state + c (mod 2^64), with Knuth's MMIX constants a and c.
 * The low bits of an LCG are weak, so it keeps the top 53 bits (the precision of a double) and divides by 2^53.
 */
double rng_uniform(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}
