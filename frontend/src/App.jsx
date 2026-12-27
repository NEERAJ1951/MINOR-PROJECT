
import { useState, useEffect } from "react";
import LoadingScreen from "./LoadingScreen";

import LiveThreats from "./LiveThreats";
import LogAnalysis from "./LogAnalysis";
import Prediction from "./Prediction";
import RiskAnalysis from "./RiskAnalysis";
import Reports from "./Reports";
import SettingsPage from "./Settings";

import {
  ShieldCheck, LayoutDashboard, Activity, FileText,
  BrainCircuit, AlertTriangle, Settings, Search,
  Bell, ShieldAlert, Globe, Server, ArrowUpRight,
  ArrowDownRight, Menu, LockKeyhole
} from "lucide-react";

import {
  ResponsiveContainer, AreaChart, Area,
  XAxis, YAxis, Tooltip, CartesianGrid
} from "recharts";

import { motion } from "framer-motion";
import "./App.css";

const navItems = [
  { name: "Dashboard", icon: LayoutDashboard },
  { name: "Live Threats", icon: Activity },
  { name: "Log Analysis", icon: FileText },
  { name: "Prediction", icon: BrainCircuit },
  { name: "Risk Analysis", icon: ShieldAlert },
  { name: "Reports", icon: FileText },
  { name: "Settings", icon: Settings }
];

const chartData = [
  { time: "09:00", threats: 12 },
  { time: "10:00", threats: 18 },
  { time: "11:00", threats: 14 },
  { time: "12:00", threats: 28 },
  { time: "13:00", threats: 20 },
  { time: "14:00", threats: 35 },
  { time: "15:00", threats: 25 },
  { time: "16:00", threats: 42 }
];

const alerts = [
  { name: "Suspicious Login Attempt", ip: "192.168.1.105", level: "Critical", time: "2 min ago" },
  { name: "Unusual Network Traffic", ip: "10.0.0.24", level: "High", time: "8 min ago" },
  { name: "Multiple Failed Logins", ip: "172.16.0.8", level: "Medium", time: "15 min ago" },
  { name: "Port Scanning Detected", ip: "192.168.1.22", level: "High", time: "22 min ago" }
];

function App() {
  const [active, setActive] = useState("Dashboard");
  const [menuOpen, setMenuOpen] = useState(false);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    const timer = setTimeout(() => {
      setIsLoading(false);
    }, 2500);

    return () => clearTimeout(timer);
  }, []);

  if (isLoading) {
    return <LoadingScreen />;
  }

  return (
    <div className="app">

      {/* SIDEBAR */}
      <aside className={`sidebar ${menuOpen ? "show" : ""}`}>

        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={25} />
          </div>

          <div>
            <h2>CyberShield<span>AI</span></h2>
            <small>SECURITY INTELLIGENCE</small>
          </div>
        </div>

        <div className="nav-label">MAIN MENU</div>

        <nav>
          {navItems.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-item ${active === name ? "active" : ""}`}
              onClick={() => {
                setActive(name);
                setMenuOpen(false);
              }}
            >
              <Icon size={19} />
              <span>{name}</span>
              {name === "Live Threats" && <i className="nav-dot" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">

          <div className="system-status">
            <span className="status-dot" />
            <div>
              <strong>System Protected</strong>
              <small>All systems operational</small>
            </div>
          </div>

          <div className="profile">
            <div className="avatar">A</div>
            <div>
              <strong>Administrator</strong>
              <small>Security Analyst</small>
            </div>
          </div>

        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main">

        {/* TOPBAR */}
        <header className="topbar">

          <div className="top-left">

            <button
              className="menu-btn"
              onClick={() => setMenuOpen(!menuOpen)}
            >
              <Menu size={22} />
            </button>

            <div>
              <div className="breadcrumb">
                Workspace / <span>{active}</span>
              </div>
              <h1>{active}</h1>
            </div>

          </div>

          <div className="top-actions">

            <div className="search-box">
              <Search size={17} />
              <input placeholder="Search anything..." />
              <span>⌘ K</span>
            </div>

            <button className="icon-btn">
              <Bell size={19} />
              <i />
            </button>

            <div className="top-avatar">A</div>

          </div>
        </header>

        {/* PAGE ROUTING */}

        {active === "Live Threats" ? (

          <LiveThreats />

        ) : active === "Log Analysis" ? (

          <LogAnalysis />

        ) : active === "Prediction" ? (

          <Prediction />

        ) : active === "Risk Analysis" ? (

          <RiskAnalysis />

        ) : active === "Reports" ? (

          <Reports />

        ) : active === "Settings" ? (

          <SettingsPage />

        ) : active === "Dashboard" ? (

          /* DASHBOARD PAGE */

          <div className="content">

            <section className="welcome">
              <div>
                <p className="eyebrow">SECURITY OVERVIEW</p>
                <h2>Security at a glance<span>.</span></h2>
                <p className="muted">
                  Monitor, analyze and protect your digital environment.
                </p>
              </div>

              <div className="live-badge">
                <span className="status-dot" />
                LIVE MONITORING
              </div>

              <div className="hero-visual" aria-hidden="true">
                <div className="hero-orbit orbit-one" />
                <div className="hero-orbit orbit-two" />
                <div className="hero-orbit orbit-three" />

                <div className="hero-shield">
                  <ShieldCheck size={76} strokeWidth={1.3} />
                </div>

                <span className="hero-particle particle-one" />
                <span className="hero-particle particle-two" />
                <span className="hero-particle particle-three" />
              </div>
            </section>

            {/* STATISTICS */}
            <section className="stats-grid">

              <StatCard
                icon={Activity}
                label="Total Events"
                value="24,892"
                change="+12.8%"
                positive
              />

              <StatCard
                icon={ShieldAlert}
                label="Threats Detected"
                value="1,284"
                change="+8.2%"
              />

              <StatCard
                icon={LockKeyhole}
                label="Blocked Attacks"
                value="856"
                change="+5.4%"
                positive
              />

              <StatCard
                icon={Globe}
                label="System Risk Score"
                value="24.6%"
                change="-3.1%"
                positive
              />

            </section>

            {/* CHART AND RISK */}
            <section className="middle-grid">

              <motion.div
                className="panel chart-panel"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
              >

                <div className="panel-heading">
                  <div>
                    <h3>Threat Activity</h3>
                    <p>Threat detection over the last 8 hours</p>
                  </div>
                  <span className="period">TODAY ▾</span>
                </div>

                <div className="chart-summary">
                  <strong>1,284</strong>
                  <span className="trend">
                    <ArrowUpRight size={15} /> 8.2%
                  </span>
                </div>

                <div className="chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData}>

                      <defs>
                        <linearGradient
                          id="threatGradient"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop
                            offset="0%"
                            stopColor="#10B981"
                            stopOpacity={0.3}
                          />
                          <stop
                            offset="100%"
                            stopColor="#10B981"
                            stopOpacity={0}
                          />
                        </linearGradient>
                      </defs>

                      <CartesianGrid
                        stroke="#252a2e"
                        strokeDasharray="3 5"
                        vertical={false}
                      />

                      <XAxis
                        dataKey="time"
                        stroke="#777"
                        tickLine={false}
                        axisLine={false}
                      />

                      <YAxis
                        stroke="#777"
                        tickLine={false}
                        axisLine={false}
                      />

                      <Tooltip
                        contentStyle={{
                          background: "#151a1d",
                          border: "1px solid #30383b",
                          borderRadius: 10
                        }}
                      />

                      <Area
                        type="monotone"
                        dataKey="threats"
                        stroke="#10B981"
                        strokeWidth={2.5}
                        fill="url(#threatGradient)"
                      />

                    </AreaChart>
                  </ResponsiveContainer>
                </div>

              </motion.div>

              <motion.div
                className="panel risk-panel"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
              >

                <div className="panel-heading">
                  <div>
                    <h3>Overall Risk</h3>
                    <p>AI-powered risk assessment</p>
                  </div>
                  <BrainCircuit size={20} className="green-icon" />
                </div>

                <div className="risk-circle">
                  <div className="risk-inner">
                    <strong>24.6<span>%</span></strong>
                    <small>LOW RISK</small>
                  </div>
                </div>

                <p className="risk-description">
                  Your system is currently operating within a safe risk range.
                </p>

                <div className="risk-footer">
                  <span>Risk threshold</span>
                  <strong>30%</strong>
                </div>

                <div className="risk-track">
                  <div />
                </div>

              </motion.div>

            </section>

            {/* ALERTS AND SYSTEM HEALTH */}
            <section className="bottom-grid">

              <div className="panel alerts-panel">

                <div className="panel-heading">
                  <div>
                    <h3>Recent Security Alerts</h3>
                    <p>Latest detected suspicious activities</p>
                  </div>

                  <button
                    className="text-btn"
                    onClick={() => setActive("Live Threats")}
                  >
                    View all <ArrowUpRight size={14} />
                  </button>
                </div>

                <div className="alerts-list">

                  {alerts.map((alert, index) => (
                    <div className="alert-row" key={index}>

                      <div className="alert-symbol">
                        <AlertTriangle size={17} />
                      </div>

                      <div className="alert-info">
                        <strong>{alert.name}</strong>
                        <small>{alert.ip}</small>
                      </div>

                      <span className={`severity ${alert.level.toLowerCase()}`}>
                        {alert.level}
                      </span>

                      <small className="alert-time">
                        {alert.time}
                      </small>

                    </div>
                  ))}

                </div>
              </div>

              <div className="panel system-panel">

                <div className="panel-heading">
                  <div>
                    <h3>System Health</h3>
                    <p>Infrastructure status</p>
                  </div>
                  <Server size={20} className="green-icon" />
                </div>

                <HealthRow
                  name="CPU Usage"
                  value="32%"
                  percent="32%"
                />

                <HealthRow
                  name="Memory Usage"
                  value="58%"
                  percent="58%"
                />

                <HealthRow
                  name="Network Load"
                  value="41%"
                  percent="41%"
                />

                <div className="health-footer">
                  <span className="status-dot" />
                  All services running normally
                </div>

              </div>

            </section>

            <footer>
              © 2026 CyberShield AI
              <span>Intelligent Security. Proactive Protection.</span>
            </footer>

          </div>

        ) : (

          /* OTHER PAGES */
          <div className="content">
            <section className="welcome">
              <div>
                <p className="eyebrow">SECURITY INTELLIGENCE</p>
                <h2>{active}<span>.</span></h2>
                <p className="muted">
                  This module is currently under development.
                </p>
              </div>
            </section>

            <div
              className="panel"
              style={{ padding: "35px", marginTop: "25px" }}
            >
              <BrainCircuit
                size={35}
                className="green-icon"
              />

              <h3 style={{ marginTop: "18px", color: "#ebebeb" }}>
                {active} Module
              </h3>

              <p style={{
                marginTop: "10px",
                color: "#879497",
                fontSize: "13px"
              }}>
                This section will be developed and connected to the
                CyberShield AI backend in the upcoming development stages.
              </p>
            </div>
          </div>

        )}

      </main>
    </div>
  );
}


/* STAT CARD COMPONENT */

function StatCard({ icon: Icon, label, value, change, positive }) {
  return (
    <motion.div
      className="panel stat-card"
      whileHover={{ y: -4 }}
    >

      <div className="stat-top">
        <div className="stat-icon">
          <Icon size={20} />
        </div>

        <span className={`stat-change ${positive ? "good" : "bad"}`}>
          {positive
            ? <ArrowDownRight size={14} />
            : <ArrowUpRight size={14} />
          }
          {change}
        </span>
      </div>

      <p>{label}</p>
      <h2>{value}</h2>
      <small>Compared to previous period</small>

    </motion.div>
  );
}


/* SYSTEM HEALTH COMPONENT */

function HealthRow({ name, value, percent }) {
  return (
    <div className="health-row">

      <div>
        <span>{name}</span>
        <strong>{value}</strong>
      </div>

      <div className="health-track">
        <div style={{ width: percent }} />
      </div>

    </div>
  );
}

export default App;
