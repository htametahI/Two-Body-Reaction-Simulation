
#include "construction.hh"

#include "G4Material.hh"

#include "G4Tubs.hh"
#include "G4Box.hh"
#include "G4Sphere.hh"
#include "G4Cons.hh"
#include "G4Trd.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4UnionSolid.hh"

#include "G4GeometryManager.hh"
#include "G4PhysicalVolumeStore.hh"
#include "G4LogicalVolumeStore.hh"
#include "G4SolidStore.hh"
#include "G4AssemblyVolume.hh"

#include "G4VisAttributes.hh"
#include "G4Colour.hh"

#include "Apparatus8piVacuumChamber.hh"

#include "G4SystemOfUnits.hh" // new version geant4.10 requires units

//constructor suppressed

Apparatus8piVacuumChamber::~Apparatus8piVacuumChamber()
{
    // LogicalVolumes in ConstructApparatus8piVacuumChamber
    delete fVacuumChamberSphereLog;

}// end ::~Apparatus8piVacuumChamber

///////////////////////////////////////////////////////////////////////
//ConstructApparatus8piVacuumChamber builds the vacuum Chamber at the origin
///////////////////////////////////////////////////////////////////////
void Apparatus8piVacuumChamber::Build(G4LogicalVolume* expHallLog)
{ 
    fExpHallLog = expHallLog;

    BuildApparatus8piVacuumChamberSphere();               //Includes a vacuum

    PlaceApparatus8piVacuumChamberSphere();

}//end ::Build

void Apparatus8piVacuumChamber::BuildApparatus8piVacuumChamberSphere()
{
    // Set visualization attributes
    G4VisAttributes* visAtt = new G4VisAttributes(G4Colour(0.4,0.2,1.0));
    visAtt->SetVisibility(true);

    G4double startPhi = 0;
    G4double endPhi = 2*M_PI;

    G4double startTheta = 0;
    G4double endTheta = M_PI;

    // 1.5 mm thick Al
	fVacuumChamberOuterRadius = (203.2 / 2.)*mm; // Ref: IEM0195D-Rev.A (8 inch shell)   outer diameter = 203.2 mm, radius = 101.6 mm   (Default: 89.4*mm) 
    fVacuumChamberInnerRadius = (fVacuumChamberOuterRadius - 1.5)*mm; // Ref: IEM0195D-Rev.A (0.06 inch thick)   Default: 84.4*mm
    fVacuumChamberSphereMaterial = "Aluminum"; // Default "Delrin" plastic

    G4double innerRadius = fVacuumChamberInnerRadius;
    G4double outerRadius = fVacuumChamberOuterRadius;

    G4Sphere* fVacuumChamberSphere = new G4Sphere("VacuumChamberSphere", innerRadius, outerRadius, startPhi, endPhi, startTheta, endTheta);

    // Cut the holes for beampipe
    // Ref drawings IEM0195D-Rev.A
    G4Tubs* fVacuumChamberEntranceHole = new G4Tubs("VacuumChamberEntranceHole", 0.*mm, 50.8/2.*mm, 5.*mm, startPhi, endPhi);
    G4Tubs* fVacuumChamberExitHole = new G4Tubs("VacuumChamberExitHole", 0.*mm, 63.5/2.*mm, 5.*mm, startPhi, endPhi);

    G4SubtractionSolid* fVacuumChamberMinusHole = new G4SubtractionSolid("VacuumChamberMinusHole", fVacuumChamberSphere, fVacuumChamberEntranceHole, 0, G4ThreeVector(0, 0, -outerRadius));
    G4SubtractionSolid* fVacuumChamberMinusBothHoles = new G4SubtractionSolid("VacuumChamberMinusBothHoles", fVacuumChamberMinusHole, fVacuumChamberExitHole, 0, G4ThreeVector(0, 0, +outerRadius));

    // Add the "lip" connecting the two parts of the sphere
    // ref drawings IEM0195D-Rev.A and IEM0198C-Rev.A
    G4Tubs* fVacuumChamberLip = new G4Tubs("VacuumChamberLip", 162./2.*mm, 184./2.*mm, 5.5/2.*mm, startPhi, endPhi);

    G4ThreeVector offsetLip(-50.8*mm, 0, 0);
    G4RotationMatrix* rotateLip = new G4RotationMatrix();
    rotateLip->rotateY(90*deg);
    G4Transform3D transformLip(*rotateLip, offsetLip);

    G4UnionSolid* fVacuumChamberSphereWithLip = new G4UnionSolid("VacuumChamberSphereWithLip", fVacuumChamberMinusBothHoles, fVacuumChamberLip, transformLip);

    G4Material* vacuumChamberSphereMat = G4Material::GetMaterial(fVacuumChamberSphereMaterial);
    fVacuumChamberSphereLog = new G4LogicalVolume(fVacuumChamberSphereWithLip, vacuumChamberSphereMat, "VacuumChamberSphereLog", 0, 0, 0);
    fVacuumChamberSphereLog->SetVisAttributes(visAtt);

}//end ::Apparatus8piVacuumChamberCylinder


///////////////////////////////////////////////////////////////////////
//methods used in Build()
///////////////////////////////////////////////////////////////////////

void Apparatus8piVacuumChamber::PlaceApparatus8piVacuumChamberSphere()
{
    G4double zPosition;
    zPosition = 0.0;
    G4ThreeVector move(0, 0, zPosition);
    // Establish physical volumes
    fVacuumChamberSpherePhys = new G4PVPlacement(0, move, fVacuumChamberSphereLog, "VacuumChamberSpherePhys", fExpHallLog, false, 0);
}//end ::PlaceApparatus8piVacuumChamberCylinder()
