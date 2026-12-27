
import {
  ShieldAlert,
  AlertTriangle,
  ShieldCheck,
  Activity,
  Server,
  Globe,
  LockKeyhole
} from "lucide-react";

import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid
} from "recharts";

import { motion } from "framer-motion";
import "./RiskAnalysis.css";

const riskData = [
  { name: "Critical", value: 12, color: "#ef4444" },
  { name: "High", value: 28, color: "#f97316" },
  { name: "Medium", value: 35, color: "#eab308" },
  { name: "Low", value: 25, color: "#10b981" }
];

const vulnerabilityData = [
  { name: "Network", risk: 82 },
  { name: "Authentication", risk: 68 },
  { name: "Endpoints", risk: 54 },
  { name: "Database", risk: 35 },
  { name: "Firewall", risk: 22 }
];

const riskFactors = [
  {
    name: "Unusual Network Traffic",
    category: "Network",
    level: "Critical",
    icon: Globe
  },
  {
    name: "Repeated Failed Logins",
    category: "Authentication",
    level: "High",
    icon: LockKeyhole
  },
  {
    name: "Suspicious System Activity",
    category: "Endpoint",
    level: "Medium",
    icon: Server
  },
  {
    name: "Abnormal Traffic Patterns",
    category: "Network",
    level: "Low",
    icon: Activity
  }
];

function RiskAnalysis() {
  return (
    <div className="content risk-analysis-page">

      {/* HEADER */}
      <section className="welcome">
        <div>
          <p className="eyebrow">SECURITY INTELLIGENCE</p>
          <h2>Risk Analysis<span>.</span></h2>
          <p className="muted">
            Understand security risks and identify vulnerable areas.
          </p>
        </div>

        <div className="live-badge">
          <span className="status-dot" />
          RISK MONITORING
        </div>
      </section>

      {/* RISK SUMMARY */}
      <section className="risk-summary-grid">

        <motion.div
          className="panel overall-risk-card"
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <div className="panel-heading">
            <div>
              <h3>Overall Risk Score</h3>
              <p>System-wide risk assessment</p>
            </div>
            <ShieldAlert className="green-icon" />
          </div>

          <div className="overall-risk-value">
            <strong>24.6%</strong>
            <span>LOW RISK</span>
          </div>

          <div className="overall-risk-track">
            <div />
          </div>

          <p className="risk-note">
            Current demo risk score is within the safe threshold.
          </p>
        </motion.div>

        <div className="panel risk-stat-card">
          <div className="risk-stat-icon critical-icon">
            <AlertTriangle size={20} />
          </div>
          <p>Critical Risks</p>
          <h2>12</h2>
          <small>Require immediate attention</small>
        </div>

        <div className="panel risk-stat-card">
          <div className="risk-stat-icon high-icon">
            <ShieldAlert size={20} />
          </div>
          <p>High Risks</p>
          <h2>28</h2>
          <small>Require investigation</small>
        </div>

        <div className="panel risk-stat-card">
          <div className="risk-stat-icon safe-icon">
            <ShieldCheck size={20} />
          </div>
          <p>Low Risks</p>
          <h2>25</h2>
          <small>Currently under control</small>
        </div>

      </section>

      {/* CHARTS */}
      <section className="risk-charts-grid">

        <div className="panel risk-distribution-panel">

          <div className="panel-heading">
            <div>
              <h3>Risk Distribution</h3>
              <p>Breakdown of detected risk levels</p>
            </div>
          </div>

          <div className="risk-pie-container">

            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={riskData}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={65}
                  outerRadius={95}
                  paddingAngle={4}
                  stroke="none"
                >
                  {riskData.map((item, index) => (
                    <Cell key={index} fill={item.color} />
                  ))}
                </Pie>

                <Tooltip
                  contentStyle={{
                    background: "#151a1d",
                    border: "1px solid #30383b",
                    borderRadius: 10
                  }}
                />
              </PieChart>
            </ResponsiveContainer>

            <div className="risk-pie-center">
              <strong>100%</strong>
              <small>RISK DATA</small>
            </div>

          </div>

          <div className="risk-legend">
            {riskData.map((item) => (
              <div key={item.name}>
                <span>
                  <i style={{ background: item.color }} />
                  {item.name}
                </span>
                <strong>{item.value}%</strong>
              </div>
            ))}
          </div>

        </div>

        <div className="panel vulnerability-panel">

          <div className="panel-heading">
            <div>
              <h3>Vulnerability Assessment</h3>
              <p>Risk score by system component</p>
            </div>
          </div>

          <div className="vulnerability-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={vulnerabilityData}
                layout="vertical"
                margin={{ left: 10, right: 20 }}
              >
                <CartesianGrid
                  stroke="#252a2e"
                  strokeDasharray="3 5"
                  horizontal={false}
                />

                <XAxis
                  type="number"
                  domain={[0, 100]}
                  stroke="#777"
                  tickLine={false}
                  axisLine={false}
                />

                <YAxis
                  dataKey="name"
                  type="category"
                  width={105}
                  stroke="#aab5b5"
                  tickLine={false}
                  axisLine={false}
                  fontSize={10}
                />

                <Tooltip
                  contentStyle={{
                    background: "#151a1d",
                    border: "1px solid #30383b",
                    borderRadius: 10
                  }}
                />

                <Bar
                  dataKey="risk"
                  fill="#10b981"
                  radius={[0, 5, 5, 0]}
                  barSize={13}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

        </div>

      </section>

      {/* RISK FACTORS */}
      <section className="panel risk-factors-panel">

        <div className="panel-heading">
          <div>
            <h3>Identified Risk Factors</h3>
            <p>Examples of security events and their risk levels</p>
          </div>
        </div>

        <div className="risk-factor-list">

          {riskFactors.map((factor, index) => {
            const Icon = factor.icon;

            return (
              <div className="risk-factor-row" key={index}>

                <div className="risk-factor-icon">
                  <Icon size={18} />
                </div>

                <div className="risk-factor-info">
                  <strong>{factor.name}</strong>
                  <small>{factor.category}</small>
                </div>

                <span className={`risk-factor-badge ${factor.level.toLowerCase()}`}>
                  {factor.level}
                </span>

              </div>
            );
          })}

        </div>

      </section>

      {/* RECOMMENDATIONS */}
      <section className="panel risk-recommendations">

        <div className="panel-heading">
          <div>
            <h3>Security Recommendations</h3>
            <p>Suggested actions to improve system security</p>
          </div>
          <ShieldCheck className="green-icon" />
        </div>

        <ul>
          <li>Enable multi-factor authentication for important accounts.</li>
          <li>Monitor repeated failed login attempts.</li>
          <li>Review unusual network traffic regularly.</li>
          <li>Keep operating systems and security software updated.</li>
        </ul>

      </section>

      <div className="risk-demo-note">
        <AlertTriangle size={16} />
        <span>
          This page currently displays sample risk data for frontend demonstration.
          Actual risk assessment will be connected to the ML model and backend later.
        </span>
      </div>

    </div>
  );
}

export default RiskAnalysis;
