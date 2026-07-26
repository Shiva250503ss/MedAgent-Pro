import { ChatShell } from "@/components/chat/ChatShell";
import { Header } from "@/components/Header";

export default function Home() {
  return (
    <div className="flex h-dvh flex-col">
      <Header />
      <ChatShell />
    </div>
  );
}
