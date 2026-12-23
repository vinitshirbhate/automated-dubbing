"""Live stage and work-unit progress for interactive terminals."""

from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn


class LiveProgress:
    def __init__(self, console):
        self.view = Progress(
            TextColumn("{task.fields[state]}", markup=False),
            TextColumn("{task.description}", markup=False),
            BarColumn(bar_width=14),
            TimeElapsedColumn(),
            TextColumn("{task.fields[detail]}", markup=False),
            console=console,
            refresh_per_second=6,
        )
        self.active = []

    def __enter__(self):
        self.view.start()
        return self

    def __exit__(self, *exc):
        self.view.stop()

    def begin(self, name):
        task = self.view.add_task(name, total=None, state="Run", detail="")
        self.active.append(task)
        return task

    def update(self, detail, *, completed=None, total=None):
        if not self.active:
            return
        task = self.active[-1]
        if total is None:
            self.view.update(task, detail=detail)
        else:
            self.view.update(task, total=total, completed=completed, detail=detail)

    def end(self, task, state):
        self.active.pop()
        self.view.update(
            task, completed=1 if state == "Done" else 0, total=1, state=state, detail=""
        )
        self.view.stop_task(task)
