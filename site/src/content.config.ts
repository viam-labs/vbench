import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const scores = defineCollection({
  loader: glob({ base: './scores', pattern: '*.json' }),
  schema: z.object({
    module: z.url({ protocol: /^https?$/, hostname: /.+/ }),
    scores: z.array(z.object({ pass: z.boolean(), error: z.unknown().optional() })),
  }),
});

export const collections = { scores };
