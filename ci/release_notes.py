"""Print the HISTORY.rst section for a release.

Usage: python release_notes.py HISTORY.rst X.Y.Z

Dependencies: python standard library; no third-party dependencies.

If X.Y.Z is not the most recent release section of HISTORY.rst, this script
exits with a nonzero exit code.  Otherwise, the output is intended to be
used as the body of a github release object.
"""
import itertools
import re
import sys


def main(history_path, target_version):
    """Print the release notes for ``target_version`` to stdout.

    ``HISTORY.rst`` is read from the top only until the end of the
    ``target_version`` section, since older releases don't matter here.

    Args:
        history_path (str): Path to the ``HISTORY.rst`` file.
        target_version (str): The version being released, e.g. ``2.4.13``.

    Returns:
        ``None``

    Raises:
        SystemExit: If ``HISTORY.rst`` has a non-empty "Unreleased Changes"
            section, if its most recent release section isn't
            ``target_version``, or if it has no release sections at all.
    """
    with open(history_path, encoding='utf-8') as history_file:
        # Invariant: section headers in HISTORY.rst are a title line
        # underlined with dashes, so we need to look one line ahead to know
        # whether a line is a title.  The document title uses '=', so it's
        # deliberately not treated as a section.
        lines = itertools.chain((line.rstrip() for line in history_file), [''])
        release_section_start_line = None
        in_release_section = False
        release_notes = []
        for line_no, (line, next_line) in enumerate(itertools.pairwise(lines)):
            if (line.startswith(target_version) 
                    and re.fullmatch(r'-{3,}', next_line)):
                release_section_start_line = line_no
                in_release_section = True
                continue
                
            if in_release_section:
                if re.fullmatch(r'-{3,}', line):
                    continue
                if line.strip() == '':
                    in_release_section = False
                    break
                release_notes.append(line)

        if release_section_start_line is None:
            raise AssertionError(
                f"Could not find version {target_version} in HISTORY.")

    print('\n'.join(release_notes).strip())


if __name__ == '__main__':
    main(*sys.argv[1:])
