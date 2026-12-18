import { Mail } from "lucide-react";
import { INSTITUTION_INFO } from "@/lib/constants";

export function TeamSection() {
  const { supervisor, teamMembers } = INSTITUTION_INFO;

  return (
    <section id="team" className="bg-[#F5F7FA] py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="mb-8">
          <h2 className="text-[28px] font-semibold leading-[36px] text-[#0B1F3A]">
            Research Team &amp; Academic Supervision
          </h2>
          <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#64748B]">
            Academic thesis and research prototype developed at{" "}
            {INSTITUTION_INFO.university}, {INSTITUTION_INFO.city}.
          </p>
        </div>

        {/* Institution Block */}
        <div className="mb-6 grid grid-cols-1 gap-6 rounded-xl border border-[#E2E8F0] bg-white p-6 md:grid-cols-2 md:items-center">
          <div className="flex flex-col items-start gap-3">
            {/* eslint-disable-next-line @next/next/img-element */}
            <img
              src="/images/city-university-logo.png"
              alt="City University official logo"
              className="h-14 w-auto object-contain"
            />
            <div>
              <p className="text-lg font-semibold text-[#0B1F3A]">
                {INSTITUTION_INFO.university}
              </p>
              <p className="text-sm text-[#64748B]">{INSTITUTION_INFO.city}</p>
            </div>
          </div>

          <div className="space-y-2 border-t border-[#E2E8F0] pt-4 md:border-l md:border-t-0 md:pl-6 md:pt-0">
            <p className="text-sm font-medium text-[#0B1F3A]">
              {INSTITUTION_INFO.department}
            </p>
            <p className="text-sm text-[#1E293B]">
              <span className="font-medium text-[#64748B]">
                Research Title:{" "}
              </span>
              {INSTITUTION_INFO.researchTitle}
            </p>
            <p className="text-sm text-[#1E293B]">
              <span className="font-medium text-[#64748B]">
                Research Supervisor:{" "}
              </span>
              {supervisor.name}
            </p>
          </div>
        </div>

        {/* Supervisor Highlighted Card */}
        <div className="mb-6 rounded-xl border border-[#E2E8F0] bg-white p-6">
          <div className="flex flex-col items-start gap-4 sm:flex-row sm:items-center">
            <div className="h-20 w-20 shrink-0 overflow-hidden rounded-full border border-[#E2E8F0] bg-[#E6F6F5]">
              {/* eslint-disable-next-line @next/next/img-element */}
              <img
                src={supervisor.photo}
                alt={`Portrait of ${supervisor.name}`}
                className="h-full w-full object-cover object-top"
              />
            </div>

            <div className="min-w-0 flex-1">
              <span className="inline-block rounded-full bg-[#E6F6F5] px-2.5 py-0.5 text-[12px] font-medium text-[#0B1F3A]">
                Research Supervisor
              </span>
              <h3 className="mt-1 text-[20px] font-semibold leading-[28px] text-[#0B1F3A]">
                {supervisor.name}
              </h3>
              <p className="text-[13px] leading-[18px] text-[#64748B]">
                {supervisor.role} · {INSTITUTION_INFO.department}
              </p>
              <a
                href={`mailto:${supervisor.email}`}
                className="mt-2 inline-flex items-center gap-1.5 text-sm font-medium text-[#0B1F3A] underline decoration-[#0F9D9A] underline-offset-4 hover:text-[#14305A]"
              >
                <Mail className="h-4 w-4 text-[#0F9D9A]" />
                {supervisor.email}
              </a>
            </div>
          </div>
        </div>

        {/* 4-column Team Grid */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {teamMembers.map((member) => (
            <div
              key={member.name}
              className={`rounded-xl bg-white p-6 ${
                member.isPlaceholder
                  ? "border border-dashed border-[#CBD5E1]"
                  : "border border-[#E2E8F0]"
              }`}
            >
              {member.photo ? (
                <div className="h-14 w-14 overflow-hidden rounded-full border border-[#E2E8F0] bg-[#E6F6F5]">
                  {/* eslint-disable-next-line @next/next/img-element */}
                  <img
                    src={member.photo}
                    alt={`Portrait of ${member.name}`}
                    className="h-full w-full object-cover object-top"
                  />
                </div>
              ) : (
                <div className="flex h-14 w-14 items-center justify-center rounded-full bg-[#E6F6F5] text-base font-semibold text-[#0B1F3A]">
                  {member.initials}
                </div>
              )}

              <h3
                className={`mt-4 text-[18px] font-semibold leading-[26px] ${
                  member.isPlaceholder ? "text-[#64748B]" : "text-[#0B1F3A]"
                }`}
              >
                {member.name}
              </h3>
              <p className="mt-0.5 text-[13px] leading-[18px] text-[#64748B]">
                {member.role}
              </p>

              {member.isPlaceholder ? (
                <p className="mt-3 text-[13px] italic text-[#64748B]">
                  {member.email}
                </p>
              ) : (
                <a
                  href={`mailto:${member.email}`}
                  className="mt-3 inline-flex items-center gap-1.5 break-all text-[13px] font-medium text-[#0B1F3A] underline decoration-[#0F9D9A] underline-offset-4 hover:text-[#14305A]"
                >
                  <Mail className="h-3.5 w-3.5 shrink-0 text-[#0F9D9A]" />
                  {member.email}
                </a>
              )}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
