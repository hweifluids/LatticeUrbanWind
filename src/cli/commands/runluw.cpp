#include "luw/runluw_command.hpp"

#include "luw/deck_document.hpp"
#include "luw/runtime_paths.hpp"

#include <QDir>
#include <QFileInfo>
#include <QProcess>
#include <QProcessEnvironment>
#include <QStringList>

#include <exception>
#include <optional>
#include <ostream>

namespace luw::cli {

namespace {

enum class SolverBackend {
    Culbm,
    CoolLbmGeneric,
    FluidX3D
};

std::optional<SolverBackend> selectSolver(const DeckDocument& deck,
                                          std::ostream& error) {
    SolverBackend backend = SolverBackend::Culbm;
    if (deck.has(QStringLiteral("cfd_solver"))) {
        const QString configured = deck.textOr(QStringLiteral("cfd_solver"))
                                       .trimmed()
                                       .toLower();
        if (configured.isEmpty() || configured == QStringLiteral("culbm")
            || configured == QStringLiteral("coollbm")) {
            backend = SolverBackend::Culbm;
        } else if (configured == QStringLiteral("fluidx3d")) {
            backend = SolverBackend::FluidX3D;
        } else {
            error << "ERROR: invalid cfd_solver='"
                  << configured.toUtf8().toStdString()
                  << "' (expected 'culbm', 'coollbm', or 'fluidx3d')\n";
            return std::nullopt;
        }
    }

    if (deck.has(QStringLiteral("ibm_enabler"))) {
        const std::optional<bool> configured = deck.boolean(QStringLiteral("ibm_enabler"));
        if (!configured) {
            error << "ERROR: invalid ibm_enabler='"
                  << deck.rawOr(QStringLiteral("ibm_enabler")).toUtf8().toStdString()
                  << "' (expected a boolean value)\n";
            return std::nullopt;
        }
    }
    return backend;
}

QString backendDisplayName(SolverBackend backend) {
    if (backend == SolverBackend::CoolLbmGeneric) return QStringLiteral("CoolLBM");
    return backend == SolverBackend::Culbm
        ? QStringLiteral("CoolLBM for LatticeUrbanWind")
        : QStringLiteral("FluidX3D");
}

QString backendExecutableName(SolverBackend backend) {
    QString name = (backend == SolverBackend::CoolLbmGeneric)
        ? QStringLiteral("CoolLBM")
        : (backend == SolverBackend::Culbm
               ? QStringLiteral("CULBM")
               : QStringLiteral("FluidX3D"));
#ifdef _WIN32
    name += QStringLiteral(".exe");
#endif
    return name;
}

QString resolveBackendExecutable(const QString& home, SolverBackend backend) {
    const QString exeName = backendExecutableName(backend);
    if (backend == SolverBackend::CoolLbmGeneric) {
        return QDir(home).filePath(QStringLiteral("core/cfd_core/CoolLBM/bin/") + exeName);
    }
    if (backend == SolverBackend::Culbm) {
        const QString primary = QDir(home).filePath(
            QStringLiteral("core/cfd_core/CoolLBM/bin/") + exeName);
        if (QFileInfo(primary).isFile()) {
            return primary;
        }
        const QString legacy = QDir(home).filePath(
            QStringLiteral("core/cfd_core/CULBM/bin/") + exeName);
        if (QFileInfo(legacy).isFile()) {
            return legacy;
        }
        return primary;
    }
    return QDir(home).filePath(QStringLiteral("core/cfd_core/FluidX3D/bin/") + exeName);
}

void forwardAvailable(QProcess& process, std::ostream& output, std::ostream& error) {
    const QByteArray standardOutput = process.readAllStandardOutput();
    if (!standardOutput.isEmpty()) {
        output.write(standardOutput.constData(), static_cast<std::streamsize>(standardOutput.size()));
        output.flush();
    }
    const QByteArray standardError = process.readAllStandardError();
    if (!standardError.isEmpty()) {
        error.write(standardError.constData(), static_cast<std::streamsize>(standardError.size()));
        error.flush();
    }
}

} // namespace

int run_runluw(const CommandArguments& arguments,
               std::ostream& output,
               std::ostream& error) {
    if (arguments.size() == 1U
        && (arguments.front() == "--help" || arguments.front() == "-h")) {
        output << "Usage: runluw <path-to-deck> [solver-arguments]\n\n"
                  "Selects the CFD backend from cfd_solver in the deck (or CoolLBM directly for *.coollbm).\n"
                  "The default for *.luw/*.luwdg/*.luwpf decks is CoolLBM for LatticeUrbanWind\n"
                  "(cfd_solver=coollbm or legacy cfd_solver=culbm).\n";
        return 0;
    }
    if (arguments.empty() || arguments.front().empty()) {
        error << "ERROR: runluw requires a deck path\n"
                 "Usage: runluw <path-to-deck> [solver-arguments]\n";
        return 2;
    }

    const QFileInfo deckInfo(QString::fromStdString(arguments.front()));
    const QString deckPath = deckInfo.absoluteFilePath();
    if (!QFileInfo(deckPath).isFile()) {
        error << "ERROR: deck not found at: " << deckPath.toUtf8().toStdString() << '\n';
        return 2;
    }

    std::optional<SolverBackend> backend;
    if (deckInfo.suffix().compare(QStringLiteral("coollbm"), Qt::CaseInsensitive) == 0) {
        backend = SolverBackend::CoolLbmGeneric;
    } else {
        try {
            backend = selectSolver(DeckDocument::load(deckPath), error);
        } catch (const std::exception& exception) {
            error << "ERROR: cannot read solver configuration from "
                  << deckPath.toUtf8().toStdString() << ": " << exception.what() << '\n';
            return 2;
        }
    }
    if (!backend) return 2;

    const QString home = detectInstallRoot();
    const QString executableName = backendExecutableName(*backend);
    const QString executable = resolveBackendExecutable(home, *backend);
    if (!QFileInfo(executable).isFile()) {
        error << "ERROR: selected " << backendDisplayName(*backend).toStdString()
              << " executable not found at: "
              << executable.toUtf8().toStdString()
              << ". Please verify LUW_HOME and the installation layout.\n";
        return 1;
    }

    QStringList forwarded{deckPath};
    for (std::size_t index = 1; index < arguments.size(); ++index) {
        forwarded.push_back(QString::fromStdString(arguments[index]));
    }

    QProcess process;
    process.setProgram(executable);
    process.setArguments(forwarded);
    process.setWorkingDirectory(QFileInfo(executable).absolutePath());
    QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
    environment.insert(QStringLiteral("LUW_HOME"), home);
    process.setProcessEnvironment(environment);
    process.setProcessChannelMode(QProcess::SeparateChannels);
    process.setInputChannelMode(QProcess::ForwardedInputChannel);
    process.start();
    if (!process.waitForStarted(30000)) {
        error << "Failed to start " << executableName.toStdString() << ": "
              << process.errorString().toUtf8().toStdString() << '\n';
        return 1;
    }

    while (process.state() != QProcess::NotRunning) {
        process.waitForReadyRead(100);
        forwardAvailable(process, output, error);
    }
    forwardAvailable(process, output, error);
    return process.exitStatus() == QProcess::NormalExit ? process.exitCode() : 1;
}

} // namespace luw::cli
