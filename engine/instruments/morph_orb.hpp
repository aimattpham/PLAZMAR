#pragma once
#include "poly_synth.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

struct MorphCorners {
    SynthPatch tl; // (0,0) Top-Left
    SynthPatch tr; // (1,0) Top-Right
    SynthPatch bl; // (0,1) Bottom-Left
    SynthPatch br; // (1,1) Bottom-Right
};

struct BreedParents {
    SynthPatch excitation;
    SynthPatch attack;
    SynthPatch spectrum;
    SynthPatch modulation;
    SynthPatch sub;
    SynthPatch space;
};

struct MorphPoint {
    float x{0.5f};
    float y{0.5f};
    double time_sec{0.0};
};

// 4-Corner XY Morph Orb with bilinear weights (1-x)(1-y), x(1-y), (1-x)y, xy.
// Interpolates frequencies/times logarithmically, enforces locks, protects mono sub,
// and restores EXACT corner values at (0,0), (1,0), (0,1), (1,1).
SynthPatch evaluate_morph_orb(const MorphCorners& corners, float x, float y, const PatchLocks& locks = {});

// 6-family Patch Breeder (deterministic, honors locked families)
SynthPatch breed_patches(const BreedParents& parents, const PatchLocks& locks = {});

// Seeded Mutator creating 4 distinct playable children at controlled strength (0..1)
std::vector<SynthPatch> mutate_patch_seeded(const SynthPatch& base, uint32_t seed, float strength = 0.35f, int count = 4);

// Keep attack / body / tail combine across patches A, B, C
SynthPatch combine_attack_body_tail(const SynthPatch& atk_src, const SynthPatch& body_src, const SynthPatch& tail_src);

// Compute 12x12 harmonic contour energy map for luminous XY Morph Orb UI
std::vector<float> compute_morph_contour_grid(const MorphCorners& corners, int grid_res = 12);

} // namespace aether
