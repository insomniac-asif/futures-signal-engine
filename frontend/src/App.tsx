import { Routes, Route, Navigate } from "react-router-dom";
import { Header } from "./components/Header";
import { TabBar } from "./components/TabBar";
import { DrawdownPanel } from "./components/DrawdownPanel";
import { ChatWidget } from "./components/ChatWidget";
import { NewsPanel } from "./components/NewsPanel";
import { PaperBanner } from "./components/PaperBanner";
import { SignalsTab } from "./tabs/SignalsTab";
import { LiveTab } from "./tabs/LiveTab";
import { ProofTab } from "./tabs/ProofTab";
import { LabTab } from "./tabs/LabTab";
import { LoungeTab } from "./tabs/LoungeTab";
import { TradesTab } from "./tabs/TradesTab";
import { JournalTab } from "./tabs/JournalTab";
import { ScoreboardTab } from "./tabs/ScoreboardTab";
import { PaperTab } from "./tabs/PaperTab";
import { PerformanceTab } from "./tabs/PerformanceTab";
import { SettingsTab } from "./tabs/SettingsTab";

export function App() {
  return (
    <div className="min-h-screen text-ink font-sans">
      <PaperBanner />
      <Header />
      <DrawdownPanel />
      <TabBar />
      <main className="mx-auto max-w-6xl px-4 py-5">
        <Routes>
          <Route path="/" element={<Navigate to="/live" replace />} />
          <Route path="/live" element={<LiveTab />} />
          <Route path="/proof" element={<ProofTab />} />
          <Route path="/lab" element={<LabTab />} />
          <Route path="/signals" element={<SignalsTab />} />
          <Route path="/lounge" element={<LoungeTab />} />
          <Route path="/trades" element={<TradesTab />} />
          <Route path="/journal" element={<JournalTab />} />
          <Route path="/scoreboard" element={<ScoreboardTab />} />
          <Route path="/paper" element={<PaperTab />} />
          <Route path="/performance" element={<PerformanceTab />} />
          <Route path="/settings" element={<SettingsTab />} />
          <Route path="*" element={<Navigate to="/signals" replace />} />
        </Routes>
      </main>
      {/* Persistent panels — outside Routes so they stay across tabs */}
      <NewsPanel />
      <ChatWidget />
    </div>
  );
}
