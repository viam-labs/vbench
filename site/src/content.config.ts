import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const webUrl = z.url({ protocol: /^https?$/, hostname: /.+/ });
const assetSrc = z.union([webUrl, z.string().regex(/^\/(?!\/)[^\\]+$/)]);

const link = z.object({
  name: z.string().min(1),
  url: webUrl,
});

const policySchema = z.discriminatedUnion('kind', [
  z.object({
    kind: z.literal('reference'),
    module: z.object({
      name: z.string().min(1).optional(),
      url: webUrl,
    }),
  }),
  z.object({
    kind: z.literal('finetuned'),
    model: link,
    base_model: link,
    inference_module: link,
  }),
  z.object({
    kind: z.literal('checkpoint'),
    label: z.string().min(1).optional(),
    checkpoint: link,
    inference_module: link,
  }),
  z.object({
    kind: z.literal('base'),
    label: z.string().min(1).optional(),
    base_model: link,
    inference_module: link,
  }),
]);

const suites = defineCollection({
  loader: glob({ base: './suites', pattern: '*.json', generateId: ({ entry }) => entry.replace(/\.json$/, '') }),
  schema: z.object({
    title: z.string().min(1),
    description: z.string().min(1),
    tasks: z.array(z.string().min(1)).min(1),
  }),
});

const tasks = defineCollection({
  loader: glob({ base: './tasks', pattern: '*.json', generateId: ({ entry }) => entry.replace(/\.json$/, '') }),
  schema: z.object({
    title: z.string().min(1),
    short_description: z.string().min(1).optional(),
    description: z.string(),
    fragment_url: webUrl,
    preview_image: z.object({
      src: assetSrc,
      alt: z.string().min(1),
    }).optional(),
    preview_video: z.object({
      src: assetSrc,
      poster: assetSrc.optional(),
      label: z.string().min(1).optional(),
    }).optional(),
  }),
});

const entries = defineCollection({
  loader: glob({ base: './scores', pattern: '*/*/entry.json', generateId: ({ entry }) => entry.replace(/\/entry\.json$/, '') }),
  schema: z.object({
    alias: z.string().min(1).optional(),
    policy: policySchema,
  }),
});

const scores = defineCollection({
  loader: glob({
    base: './scores',
    pattern: ['*/*/*.json', '!*/*/entry.json'],
    generateId: ({ entry }) => entry.replace(/\.json$/, ''),
  }),
  schema: z.object({
    scores: z.array(z.object({ pass: z.boolean(), error: z.unknown().optional() })),
  }),
});

export type Policy = z.infer<typeof policySchema>;
export const collections = { suites, tasks, entries, scores };
