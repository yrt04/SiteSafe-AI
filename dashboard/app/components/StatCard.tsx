export type KpiTone = 'safe' | 'violation' | 'warning' | 'neutral';

interface StatCardProps {
  label: string;
  value: string | number;
  subtext: string;
  tone?: KpiTone;
}

export default function StatCard({ label, value, subtext, tone = 'neutral' }: StatCardProps) {
  return (
    <div className={`kpi-card tone-${tone}`}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      <div className="kpi-subtext">{subtext}</div>
    </div>
  );
}
