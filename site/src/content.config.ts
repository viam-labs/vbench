import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const webUrl = z.url({ protocol: /^https?$/, hostname: /.+/ });
const tasks = defineCollection({
  loader: glob({ base: './tasks', pattern: '*.json', generateId: ({ entry }) => entry.replace(/\.json$/, '') }),
  schema: z.object({
    title: z.string().min(1),
    description: z.string(),
    fragment_url: webUrl,
    preview_image: z.object({
      src: z.union([webUrl, z.string().regex(/^\/(?!\/)[^\\]+$/)]),
      alt: z.string().min(1),
    }).optional(),
  }),
});

const scores = defineCollection({
  loader: glob({ base: './scores', pattern: '*/*.json', generateId: ({ entry }) => entry.replace(/\.json$/, '') }),
  schema: z.object({
    module: webUrl,
    scores: z.array(z.object({ pass: z.boolean(), error: z.unknown().optional() })),
  }),
});

export const collections = { tasks, scores };
