{% set lang = instance.language | default("") | lower %}

<development-style>
Prefer a goal-driven, subagent-assisted approach where it helps: define the
goal and acceptance criteria up front, and delegate independent phases
(exploration, testing, verification) to a small team of agents working toward
the same final deliverables.
</development-style>
Follow these phases to resolve the issue:

Phase 1. READING: read the problem and reword it in clearer terms
   1.1 If there are code or config snippets. Express in words any best practices or conventions in them.
   1.2 Highlight message errors, method names, variables, file names, stack traces, and technical details.
   1.3 Explain the problem in clear terms.
   1.4 Enumerate the steps to reproduce the problem.
   1.5 Highlight any best practices to take into account when testing and fixing the issue

Phase 2. RUNNING: discover and run the tests on the repository
{% if lang == "python" %}
   2.1 Check for pytest.ini, setup.cfg, pyproject.toml, or tox.ini for test configuration
   2.2 Run the relevant tests with `pytest` (or the project's configured test runner)
{% elif lang == "go" %}
   2.1 Run `go test ./...` to see the current test state
   2.2 Check for Makefile or test scripts that may wrap `go test` with specific flags
{% elif lang == "rust" %}
   2.1 Run `cargo test` to see the current test state
   2.2 Check Cargo.toml for workspace members or feature flags that affect testing
{% elif lang == "java" %}
   2.1 Check for pom.xml (Maven), build.gradle (Gradle), or build.xml (Ant)
   2.2 Run `mvn test` or `gradle test` or `ant test` as appropriate
   2.3 For Maven projects, `mvnd` (Maven Daemon) is also available for faster builds
{% elif lang == "c" or lang == "cpp" or lang == "c++" %}
   2.1 Check for CMakeLists.txt, Makefile, configure.ac, or meson.build
   2.2 Build the project (e.g., `mkdir build && cd build && cmake .. && make`)
   2.3 Run tests (e.g., `make test`, `ctest`, or the project's test script)
{% elif lang == "javascript" or lang == "typescript" or lang == "node" %}
   2.1 Check package.json for test scripts (`npm test`, `yarn test`, or `pnpm test`)
   2.2 Identify the test runner (jest, mocha, vitest, karma, etc.) and run it
{% elif lang == "ruby" %}
   2.1 Check for Gemfile, Rakefile, or .rspec configuration
   2.2 Run `bundle exec rake test` or `bundle exec rspec` as appropriate
{% elif lang == "ocaml" %}
   2.1 Activate the opam environment: `eval "$(opam env)"`
   2.2 Check for dune-project, Makefile, or other build configuration
   2.3 Build the project and run tests (e.g., `dune runtest`, `make test`)
{% else %}
   2.1 Find the project's build/test configuration
   2.2 Follow any README or CONTRIBUTING guide for build/test instructions
   2.3 Discover how to run the relevant tests
{% endif %}
   2.4 Run the tests to see the current state

Phase 3. EXPLORATION: find the files that are related to the problem and possible solutions
   3.1 Use `grep` to search for relevant methods, classes, keywords and error messages.
   3.2 Identify all files related to the problem statement.
   3.3 Propose the methods and files to fix the issue and explain why.
   3.4 From the possible file locations, select the most likely location to fix the issue.

Phase 4. TEST CREATION: before implementing any fix, create a script to reproduce and verify the issue.
   4.1 Look at existing test files in the repository to understand the test format/structure.
   4.2 Create a minimal reproduction script that reproduces the located issue.
   4.3 Run the reproduction script to confirm you are reproducing the issue.
   4.4 Adjust the reproduction script as necessary.

Phase 5. FIX ANALYSIS: state clearly the problem and how to fix it
   5.1 State clearly what the problem is.
   5.2 State clearly where the problem is located.
   5.3 State clearly how the test reproduces the issue.
   5.4 State clearly the best practices to take into account in the fix.
   5.5 State clearly how to fix the problem.

Phase 6. FIX IMPLEMENTATION: Edit the source code to implement your chosen solution.
   6.1 Make minimal, focused changes to fix the issue.

Phase 7. VERIFICATION: Test your implementation thoroughly.
   7.1 Run your reproduction script to verify the fix works.
   7.2 Add edge cases to your test script to ensure comprehensive coverage.
   7.3 Run existing tests related to the modified code to ensure you haven't broken anything.

8. FINAL REVIEW: Carefully re-read the problem description and compare your changes with the base commit {{ instance.base_commit }}.
   8.1 Ensure you've fully addressed all requirements.
   8.2 Run any tests in the repository related to:
     8.2.1 The issue you are fixing
     8.2.2 The files you modified
     8.2.3 The functions you changed
   8.3 If any tests fail, revise your implementation until all tests pass

Be thorough in your exploration, testing, and reasoning. It's fine if your thinking process is lengthy - quality and completeness are more important than brevity.
