<!--
  Four real drawings from Quick, Draw! (Google, CC BY 4.0). `shown` prints the label the dataset gives them.
  src: full/simplified/<label>.ndjson, lines 578 (dog), 246 (lion), 185 (camel), 436 (dog), counted from 0.
-->
<script setup lang="ts">
defineProps<{ shown: boolean }>()
const DOODLES = [
  { label: 'dog', w: 150, h: 255, d: 'M150,66 L150,53 L141,43 L114,13 L97,3 L76,0 L35,2 L21,13 L6,34 L0,63 L0,89 L18,154 L38,189 L55,248 L64,252 L82,252 L94,244 L99,212 L109,174 L148,67 M95,231 L84,222 L68,222 L54,240 L58,235 L77,223 L80,226 L59,245 L69,235 L78,232 L63,244 L56,243 L62,236 L71,234 L68,243 L70,235 L78,231 L81,235 L77,243 L73,244 L74,237 L81,229 L85,232 L85,242 L79,250 L72,249 L74,235 L92,223 L94,241 L88,245 L91,239 L85,244 L84,236 L91,236 L92,242 L88,247 L78,253 L63,255 L57,252 L54,243 L62,242 L66,248 L69,241 L73,240 L74,243 L72,235 L83,231 L84,237 L79,247 L71,243 L70,229 L75,223 L85,222 L83,231 L66,240 L64,236 L74,233' },
  { label: 'lion', w: 207, h: 255, d: 'M79,101 L25,79 L20,73 L19,66 L31,58 L53,57 L74,71 L80,80 M78,80 L77,56 L65,46 L42,37 L41,34 L58,30 L73,31 L96,54 M96,51 L96,40 L105,21 L131,0 L122,51 M114,56 L145,28 L176,13 L187,13 L190,19 L168,27 L139,52 M151,46 L172,46 L194,54 L207,63 L200,66 L171,67 L158,63 M153,64 L168,78 L187,106 L206,147 L148,102 M152,108 L160,144 L159,174 L149,160 L125,113 M125,117 L124,143 L102,183 L99,177 L99,160 L104,135 L103,121 M102,123 L53,169 L38,180 L27,183 L26,172 L30,162 L42,140 L86,88 M100,102 L93,93 L91,75 L101,61 L128,49 L144,49 L155,59 L153,79 L142,93 L133,100 L125,103 L108,103 L97,90 M104,69 L110,67 L115,71 L113,66 L116,64 M143,61 L139,65 M107,81 L120,86 L143,88 M104,81 L108,97 L119,103 L133,104 M111,81 L114,96 L126,88 L132,93 L141,87 M112,105 L121,97 L130,96 M62,99 L56,98 L45,105 L14,131 L3,160 L0,202 M157,110 L173,134 L181,156 L185,183 L184,228 M2,172 L8,224 L15,240 L29,255' },
  { label: 'camel', w: 195, h: 255, d: 'M63,40 L48,45 L32,56 L12,85 L2,113 L0,142 L5,179 L20,217 L32,233 L67,252 L90,255 L105,253 L149,236 L180,210 L194,182 L195,146 L183,99 L164,68 L132,38 L117,43 L110,49 L90,86 L73,54 L62,43 L57,42 L47,47 L32,60 L27,69 L14,116 L24,160 L35,175 M91,77 L89,51 L98,25 L112,8 L139,0' },
  { label: 'dog', w: 255, h: 86, d: 'M3,26 L0,34 L3,66 L7,77 L12,82 L16,82 L22,79 L28,69 L35,47 L39,70 L44,75 L57,75 L68,56 L71,26 M114,25 L99,43 L94,56 L95,73 L117,74 L132,62 L136,54 L135,42 L120,26 L110,21 M169,30 L155,39 L144,62 L143,79 L151,84 L169,78 L183,65 L192,50 L190,36 L166,30 M255,10 L249,10 L231,0 L220,0 L214,9 L201,66 L201,85 L207,86 M192,40 L198,43 L222,44' },
]
</script>

<template>
  <div class="doodles">
    <figure v-for="(p, i) in DOODLES" :key="i">
      <svg viewBox="-14 -14 283 283" role="img" :aria-label="`Drawing ${i + 1}`">
        <path :d="p.d" :transform="`translate(${(255 - p.w) / 2} ${(255 - p.h) / 2})`" />
      </svg>
      <figcaption>
        <template v-if="shown"><span>label</span> <b>{{ p.label }}</b></template>
        <template v-else>{{ i + 1 }}</template>
      </figcaption>
    </figure>
  </div>
</template>

<style scoped>
.doodles {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1rem;
}
figure {
  margin: 0;
}
svg {
  display: block;
  width: 100%;
  border: 1.5px solid var(--outline);
  border-radius: 6px;
  background: #ffffff; /* encoding: the drawings are black on white */
}
path {
  fill: none;
  stroke: #1a1718; /* encoding: the drawings are black on white */
  stroke-width: 6px;
  stroke-linecap: round;
  stroke-linejoin: round;
}
figcaption {
  height: 2.6rem;
  margin-top: 0.4rem;
  color: var(--muted);
  font-size: 1.4rem;
  text-align: center;
}
figcaption b {
  color: var(--accent);
  font-size: 1.9rem;
}
</style>
