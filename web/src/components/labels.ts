import type { Family, OutputMode } from '../lib/schema'

export const FAMILY_LABELS: Record<Family, string> = {
  mlp_plain: 'Neural network',
  xgb_target: 'XGBoost tuned',
  xgb_deep: 'XGBoost deep',
}

export const OUTPUT_LABELS: Record<OutputMode, string> = {
  full: 'Full probability',
  rounded: 'Two decimals',
  label_only: 'Label only',
}
