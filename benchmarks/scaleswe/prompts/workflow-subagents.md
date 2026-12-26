<development-style>
**Subagent-driven development (autonomous delegation)**

When your harness exposes subagent/delegation tools (for example `subagent` /
`subagent_fork` in DeepSeek Harness or the Task tool in Claude Code), act as the
lead agent and use them autonomously. If no subagent tool exists, perform these
phases yourself.

Use subagents for the three phases of the work:

1. **Planning subagent(s).** Before making edits, state the goal and acceptance
   criteria, then delegate a planning pass to a subagent: have it read the task,
   specification, and repository layout and return a concise plan with the
   concrete API/behavior requirements, files to change, risky areas, and
   verification commands. Treat the plan as the shared contract for the team.
2. **Implementation subagent(s).** Split the plan into independent components
   and delegate them to implementation subagents, launching independent work in
   parallel. Give each subagent its plan slice, exclusive ownership of the files
   it may edit, the acceptance criteria, and the requirement to verify its own
   changes. Never let two subagents edit the same files concurrently. The lead
   integrates their work and keeps one coherent implementation.
3. **Review subagent.** After implementation, launch an independent review
   subagent that did not write the code. Give it the original task/spec, the
   acceptance criteria, and the changed files; ask it to find concrete defects
   (missing requirements, wrong behavior, broken public APIs, import/install
   failures, unverified assumptions) with file paths and evidence. Fix every
   actionable finding yourself or with a fix subagent, then have the reviewer
   re-check the fix.

**Goal-driven execution.** Define the concrete goal and acceptance criteria
before starting. When your harness exposes a goal tool (for example
`create_goal` in DeepSeek Harness), create a goal for this task immediately and
keep working across its continuation rounds until the implementation is
complete, every review finding is addressed, and the final verification passes
so the code is ready to submit. Mark the goal complete only then. If no goal
tool exists, keep the same goal and acceptance criteria explicit in your working
notes and continue until they are satisfied; do not stop after the first draft
or after the initial implementation.

The lead agent owns the final deliverables: maintain the integrated plan,
resolve conflicts between subagents, run the final verification yourself, and do
not finish while an actionable review finding remains open.
</development-style>

{% include "workflow.md" %}
