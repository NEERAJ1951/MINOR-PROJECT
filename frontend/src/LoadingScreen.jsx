
import { ShieldCheck } from "lucide-react";
import "./LoadingScreen.css";

function LoadingScreen() {
  return (
    <div className="loading-screen">
      <div className="loading-orbit">
        <div className="loading-shield">
          <ShieldCheck size={65} strokeWidth={1.4} />
        </div>
      </div>

      <h1>CYBER<span>SHIELD</span> AI</h1>

      <p>INITIALIZING SECURITY SYSTEM</p>

      <div className="loading-bar">
        <div className="loading-progress"></div>
      </div>

      <small>SECURE ENVIRONMENT • SYSTEM READY</small>
    </div>
  );
}

export default LoadingScreen;
