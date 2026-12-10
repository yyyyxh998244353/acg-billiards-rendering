#ifndef ACG_BALL_FINISHES_H_INCLUDED
#define ACG_BALL_FINISHES_H_INCLUDED

// Included in acg_scene_detail after Material and its texture helpers.
ACG_HD inline Material conductor(Vec reflectance,float roughness,Vec slope={}) {
    return {grey(0),reflectance,roughness,slope};
}

ACG_HD inline Material optical_finish(int number,Vec n,float footprint) {
    switch(number) {
        case 1: { // Matte, pitted ivory porcelain.
            const Relief pits=relief_wave(n,{29,37,53},footprint,.00019f/radius,n);
            return varnish(Vec{.89f,.78f,.58f}*(.91f+.08f*pits.height),.52f+.10f*pits.height,pits.gradient);
        }
        case 2: // Polished copper.
            return conductor({.955f,.614f,.358f},.14f);
        case 3: { // Brushed steel with shallow tool marks.
            const Relief marks=relief_wave(n,{5,24,69},footprint,.000065f/radius,n);
            return conductor({.63f,.68f,.73f},.27f+.07f*marks.height,marks.gradient);
        }
        case 4: { // Veined lavender marble with weathered grooves.
            const Relief bands=relief_wave(n,{13,47,-24},footprint,.00015f/radius,n);
            const float vein=marble_vein(13*(n.y+.21f*fast_sin_rad(8*n.z)),footprint);
            const Vec stone=mix({.64f,.53f,.78f},{.18f,.104f,.31f},vein);
            return varnish(stone,.41f+.11f*bands.height,bands.gradient);
        }
        case 5: { // Lacquered walnut, with pores under the finish.
            const Relief pores=relief_wave(n,{12,30,76},footprint,.000075f/radius,n);
            const Vec wood=mix({.085f,.027f,.008f},{.57f,.24f,.067f},grain(n*.53f,footprint*.53f));
            return varnish(wood,.24f+.04f*pores.height,pores.gradient);
        }
        case 7: { // Pebbled burgundy leather.
            const Relief grain_a=relief_wave(n,{52,24,34},footprint,.00024f/radius,n);
            const Relief grain_b=relief_wave(n,{-32,51,21},footprint,.00018f/radius,n);
            const float tone=.85f+.08f*grain_a.height+.07f*grain_b.height;
            return varnish(Vec{.48f,.047f,.034f}*tone,.74f+.07f*grain_a.height,grain_a.gradient+grain_b.gradient);
        }
        case 10: { // Machined blue anodized aluminum.
            const Relief grooves=relief_wave(n,{0,53,3},footprint,.00015f/radius,n);
            return conductor({.075f,.39f,.66f},.24f+.08f*grooves.height,grooves.gradient);
        }
        case 11: { // Satin brass.
            const Relief marks=relief_wave(n,{42,4,54},footprint,.000045f/radius,n);
            return conductor({.91f,.68f,.32f},.31f+.05f*marks.height,marks.gradient);
        }
        case 12: { // Dimpled cobalt glaze.
            const Relief glaze=relief_wave(n,{37,30,-49},footprint,.00013f/radius,n);
            const Vec color=mix({.014f,.05f,.32f},{.09f,.35f,.73f},.43f+.35f*glaze.height);
            return varnish(color,.18f+.09f*glaze.height,glaze.gradient);
        }
        case 13: { // Rough gray volcanic stone.
            const Relief pores=relief_wave(n,{56,31,47},footprint,.00023f/radius,n);
            const Relief relief=relief_wave(n,{-31,35,44},footprint,.00018f/radius,n);
            const float tone=.52f+.28f*pores.height+.13f*relief.height;
            return varnish(Vec{.24f,.23f,.22f}*tone,.78f+.11f*pores.height,pores.gradient+relief.gradient);
        }
        case 14: { // Polished pale green stone.
            const Relief veins=relief_wave(n,{22,41,-16},footprint,.000075f/radius,n);
            const Vec stone=mix({.12f,.40f,.20f},{.61f,.82f,.54f},.56f+.35f*veins.height);
            return varnish(stone,.25f+.07f*veins.height,veins.gradient);
        }
        default: { // Polished, circumferentially grooved chrome.
            const Relief rings=relief_wave(n,{0,39,0},footprint,.00021f/radius,n);
            return conductor({.80f,.82f,.86f},.12f+.045f*rings.height,rings.gradient);
        }
    }
}

#endif
