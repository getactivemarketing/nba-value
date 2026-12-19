// frontend/src/types/edge.ts
export interface EvTag {
  key: string; label: string; direction: 'tailwind' | 'headwind';
  verdict: 'proven' | 'neutral' | 'negative'; lift: number; detail: string;
}
export interface EvRow {
  event_id: string; matchup: string; commence_time: string; market: string; market_label: string;
  player: string; side: string; line: number; bet: string; book: string; price: number;
  link: string | null; fair_prob: number; fair_price: number; ev: number; n_books: number;
  observed_at: string; verify: boolean; bdl_player_id: number | null;
  tags: EvTag[];
  form?: EvForm | null; form_flag?: boolean;
}
export interface EvForm { hits: number; games: number; rate: number }
export interface EdgeGame {
  event_id: string; home_team: string; away_team: string; commence_time: string;
  last_lines_poll: string | null; last_props_poll: string | null; prop_markets: number;
}
export interface PriceCell { price: number; link: string | null; observed_at: string; stale: boolean; }
export interface OddsGridRow {
  player: string; line: number; side: string; prices: Record<string, PriceCell>;
  best_book?: string; fair_prob: number | null; fair_price: number | null;
}
export interface OddsResponse {
  event: { event_id: string; home_team: string; away_team: string; commence_time: string } | null;
  market: string; rows: OddsGridRow[];
}
export interface HitRate { hits: number; misses: number; pushes: number; games: number; rate: number | null; }
export interface PlayerGame {
  game_date: string; opponent: string; is_home: boolean; minutes: number; value: number; week?: number;
}
export interface PlayerResponse {
  bdl_player_id: number; name: string | null; team: string | null; market: string; line: number | null;
  opponent: string | null; is_home: boolean | null; position?: string | null;
  hit_rates: Record<'l5' | 'l10' | 'l20' | 'season' | 'vs_opponent' | 'home_away', HitRate> | null;
  games: PlayerGame[]; prices: { book: string; side: string; line: number; price: number; link: string | null; tags?: EvTag[] }[];
}
export interface ClvBlock {
  measured: number; bets: number; mean_clv: number | null; median_clv: number | null; beat_close_rate: number | null;
  std_error: number | null; verdict: string; ci95: [number, number] | null;
}
export interface RecordBlock {
  wins: number; losses: number; pushes: number; voids: number; win_rate: number | null;
  units: number; roi: number | null;
}
export interface ResultsBlock { n: number; clv: ClvBlock; record: RecordBlock; }
export interface ResultsResponse extends ResultsBlock {
  by_market: Record<string, ResultsBlock>; by_book: Record<string, ResultsBlock>;
  by_tag?: Record<string, ResultsBlock>;
  daily_clv: { date: string; mean_clv: number; n: number }[];
}

export interface NightlyLeg {
  event_id: string; matchup: string; commence_time: string; market: string; market_label: string;
  player: string; side: string; line: number; bet: string; book: string; price: number;
  fair_prob: number; ev: number; n_books: number; form: EvForm | null;
  result: 'win' | 'loss' | 'push' | 'void' | null; profit_units: number | null;
}
export interface NightlyParlay {
  book: string; legs: NightlyLeg[]; decimal: number; american: number; hit_prob: number; ev: number;
  result: 'win' | 'loss' | 'push' | null; profit_units: number | null;
}
export interface NightlyWave { wave: number; locks_at: string; locked_at: string | null; legs: NightlyLeg[] }
export interface NightlyCard {
  slate_date: string; locked_at: string; top: NightlyLeg[]; parlay: NightlyParlay | null;
  legacy?: boolean; waves?: NightlyWave[];
}
export interface NightlyRecord {
  top: { n: number; wins: number; losses: number; units: number };
  parlay: { n: number; wins: number; units: number };
}
export interface NightlyNews { event_id: string; team: string; player: string; status: string; changed_at: string }
export interface NightlyResponse {
  slate_date: string; next_lock_at: string | null; locks_at: string | null;
  tonight: NightlyCard | null; history: NightlyCard[];
  record: NightlyRecord; legacy_record: NightlyRecord & { first: string | null; last: string | null };
  news?: NightlyNews[];
  news_stale?: boolean;
}

export interface BlindPanel {
  favorable: boolean;
  opp_vs_pos_rank?: number | null; drtg_rank?: number | null; pace_rank?: number | null;
  usage_l10?: number | null; usage_change?: number | null; minutes_l5?: number | null;
  opp_rank?: number | null; share_l4?: number | null; snap_share?: number | null;
}
export type BlindResult = 'win' | 'loss' | 'push' | 'void';
export interface BlindPlayData {
  sport: string; n: number; slate_date: string; event_id: string;
  player: string; team: string | null; home_team: string | null; away_team: string | null;
  bet: string; market: string; market_label: string; side: string; line: number;
  book: string; price: number; fair_prob: number; ev: number; n_books: number;
  form: { hits?: number; games?: number; avg?: number | null; avg_games?: number | null } | null;
  position: string | null; panel: BlindPanel | null; commence_time: string;
  explanation: string; result: BlindResult | null; profit_units: number | null;
  bdl_player_id: number | null;
  headshot_url: string | null; home_logo_url: string | null; away_logo_url: string | null;
}
export interface BlindRecord { n: number; wins: number; losses: number; pushes: number; voids: number; units: number }
export interface BlindListResponse { plays: BlindPlayData[]; record: BlindRecord }
