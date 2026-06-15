plugins {
    application
}

dependencies {
    implementation(project(":mosaic-core"))

    testImplementation("io.kotest:kotest-runner-junit5:6.2.0")
    testImplementation("io.kotest:kotest-assertions-core:6.2.0")
}

application {
    mainClass.set("dev.mosaic.cli.MainKt")
}
